#!/usr/bin/env python3
"""
extract_tx_by_mac.py
--------------------
Parse a pcap file (IEEE 802.11 with Radiotap header, link type 127)
and extract all TX packets from a specific transmitter MAC address (Addr2).
Results are saved to a CSV file with timestamps and frame metadata.

Includes:
  - MAC timestamp (TSFT) extraction from the Radiotap header
  - TX / RX / TX-fail classification from Radiotap fields
    (designed for openwifi captures, also works with standard drivers)

Classification logic (openwifi-specific):
  - TX flags present (bit 15) + FAIL bit set  → "tx_fail"  (header ~13 B)
  - TX flags present (bit 15) + FAIL bit clear → "tx"
  - RX flags present (bit 14)                  → "rx"       (header ~26 B)
  - Neither TX nor RX flags present            → "tx"       (header ~28 B,
    openwifi successful TX report with MCS/noise/antenna info)

Usage:
    python extract_tx_by_mac.py <pcap_file> <mac_address> [options]

Examples:
    python extract_tx_by_mac.py capture.pcap 00:00:44:33:22:5a
    python extract_tx_by_mac.py capture.pcap 00:00:44:33:22:5a --csv output.csv
    python extract_tx_by_mac.py capture.pcap 00:00:44:33:22:5a --csv output.csv --summary
    python extract_tx_by_mac.py capture.pcap 00:00:44:33:22:5a --direction tx
    python extract_tx_by_mac.py capture.pcap 00:00:44:33:22:5a --direction rx
    python extract_tx_by_mac.py capture.pcap 00:00:44:33:22:5a --direction tx_fail

Requirements:
    No third-party libraries needed — uses Python standard library only.
"""

import argparse
import csv
import struct
import sys
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PCAP_GLOBAL_HEADER_SIZE      = 24
PCAP_PKT_HEADER_SIZE         = 16
LINKTYPE_IEEE802_11_RADIOTAP = 127

# ---------------------------------------------------------------------------
# Radiotap field definitions
# ---------------------------------------------------------------------------
# bit_position -> (name, size_bytes, alignment)
# Fields appear in strict bit order.  When a bit is set in the present
# bitmask the corresponding field data sits at the current offset
# (after applying alignment padding).
#
# Reference: https://www.radiotap.org/fields/defined

RADIOTAP_FIELDS = {
    0:  ("tsft",              8, 8),   # u64  — Timer Synchronization Function Timer
    1:  ("flags",             1, 1),   # u8   — Frame flags
    2:  ("rate",              1, 1),   # u8   — TX/RX data rate (500 kbps units)
    3:  ("channel",           4, 2),   # u16 freq + u16 flags
    4:  ("fhss",              2, 1),   # u8 hop set + u8 hop pattern
    5:  ("dbm_antsignal",     1, 1),   # s8
    6:  ("dbm_antnoise",      1, 1),   # s8
    7:  ("lock_quality",      2, 2),   # u16
    8:  ("tx_attenuation",    2, 2),   # u16
    9:  ("db_tx_attenuation", 2, 2),   # u16
    10: ("dbm_tx_power",      1, 1),   # s8
    11: ("antenna",           1, 1),   # u8
    12: ("db_antsignal",      1, 1),   # u8
    13: ("db_antnoise",       1, 1),   # u8
    14: ("rx_flags",          2, 2),   # u16  — RX status flags
    15: ("tx_flags",          2, 2),   # u16  — TX status flags
    16: ("data_retries",      1, 1),   # u8   — rts/data retry count
    17: ("xchannel",          8, 4),   # u32 flags + u16 freq + u8 chan + u8 maxpow
    18: ("mcs",               3, 1),   # u8 known + u8 flags + u8 mcs
    19: ("ampdu_status",      8, 4),   # u32 ref + u16 flags + u8 crc + u8 reserved
    20: ("vht",              12, 2),   # 12 bytes
}

# TX flags bitmask (when bit 15 is present)
TX_FLAGS_FAIL   = 0x0001   # TX failed (excessive retries / no ACK)
TX_FLAGS_CTS    = 0x0002   # Used CTS-to-self protection
TX_FLAGS_RTS    = 0x0004   # Used RTS/CTS handshake
TX_FLAGS_NOACK  = 0x0008   # Don't expect ACK
TX_FLAGS_NOSEQ  = 0x0010   # Don't overwrite sequence number

# RX flags bitmask (when bit 14 is present)
RX_FLAGS_BADPLCP = 0x0002  # Frame has bad PLCP

# Flags field (bit 1) bitmask
FLAGS_BADFCS = 0x40        # Frame failed FCS check

# 802.11 frame type labels
FRAME_TYPES = {0: "Mgmt", 1: "Ctrl", 2: "Data", 3: "Ext"}

FRAME_SUBTYPES = {
    0: {0: "Assoc-Req", 1: "Assoc-Resp", 2: "Reassoc-Req", 3: "Reassoc-Resp",
        4: "Probe-Req", 5: "Probe-Resp", 8: "Beacon", 10: "Disassoc",
        11: "Auth", 12: "Deauth"},
    1: {8: "BlockAckReq", 9: "BlockAck", 10: "PS-Poll",
        11: "RTS", 12: "CTS", 13: "ACK"},
    2: {0: "Data", 4: "Null", 8: "QoS-Data", 12: "QoS-Null"},
    3: {},
}

CSV_HEADER = [
    "packet_index",
    "timestamp_epoch_s",
    "timestamp_ms",
    "delta_ms",
    "mac_timestamp_us",
    "mac_delta_us",
    "direction",
    "tx_flags_raw",
    "rx_flags_raw",
    "data_retries",
    "timestamp_utc",
    "transmitter_addr2",
    "receiver_addr1",
    "addr3",
    "frame_type",
    "frame_subtype",
    "data_rate_mbps",
    "signal_dbm",
    "noise_dbm",
    "length_bytes",
]

# ---------------------------------------------------------------------------
# Radiotap parser
# ---------------------------------------------------------------------------

def parse_radiotap(data: bytes):
    """
    Parse a Radiotap header and return a dict of field_name -> value.

    Handles extension present words (bit 31 chains) and correct alignment
    for every standard field up to bit 20 (VHT).

    Returns dict with only the fields actually present in the bitmask.
    """
    if len(data) < 8:
        return {}

    rt_ver, rt_pad, rt_len = struct.unpack_from("<BBH", data, 0)
    if rt_len > len(data):
        rt_len = len(data)

    # Collect all present-flag words
    present_words = []
    off = 4
    while True:
        if off + 4 > rt_len:
            return {}
        pw = struct.unpack_from("<I", data, off)[0]
        present_words.append(pw)
        off += 4
        if not (pw & (1 << 31)):
            break

    result = {}
    result["_rt_len"] = rt_len
    result["_present_words"] = present_words
    cursor = off

    for word_idx, pw in enumerate(present_words):
        for bit in range(31):
            if not (pw & (1 << bit)):
                continue
            field_id = word_idx * 32 + bit
            info = RADIOTAP_FIELDS.get(field_id)
            if info is None:
                # Unknown field — can't determine its size, stop here
                return result

            name, size, align = info

            # Alignment padding
            if align > 1:
                cursor = (cursor + align - 1) & ~(align - 1)

            if cursor + size > rt_len:
                return result

            chunk = data[cursor:cursor + size]

            if name == "tsft":
                result["tsft"] = struct.unpack_from("<Q", chunk)[0]
            elif name == "flags":
                result["flags"] = chunk[0]
            elif name == "rate":
                result["rate"] = chunk[0]
            elif name == "channel":
                freq, ch_flags = struct.unpack_from("<HH", chunk)
                result["channel_freq"] = freq
                result["channel_flags"] = ch_flags
            elif name == "dbm_antsignal":
                result["dbm_antsignal"] = struct.unpack_from("<b", chunk)[0]
            elif name == "dbm_antnoise":
                result["dbm_antnoise"] = struct.unpack_from("<b", chunk)[0]
            elif name == "antenna":
                result["antenna"] = chunk[0]
            elif name == "rx_flags":
                result["rx_flags"] = struct.unpack_from("<H", chunk)[0]
            elif name == "tx_flags":
                result["tx_flags"] = struct.unpack_from("<H", chunk)[0]
            elif name == "data_retries":
                result["data_retries"] = chunk[0]
            elif name == "mcs":
                result["mcs_known"] = chunk[0]
                result["mcs_flags"] = chunk[1]
                result["mcs_index"] = chunk[2]
            elif name == "dbm_tx_power":
                result["dbm_tx_power"] = struct.unpack_from("<b", chunk)[0]
            elif name == "db_antsignal":
                result["db_antsignal"] = chunk[0]
            elif name == "db_antnoise":
                result["db_antnoise"] = chunk[0]
            elif name == "lock_quality":
                result["lock_quality"] = struct.unpack_from("<H", chunk)[0]
            elif name == "tx_attenuation":
                result["tx_attenuation"] = struct.unpack_from("<H", chunk)[0]
            elif name == "db_tx_attenuation":
                result["db_tx_attenuation"] = struct.unpack_from("<H", chunk)[0]
            elif name == "ampdu_status":
                ref, flags = struct.unpack_from("<IH", chunk)
                result["ampdu_ref"] = ref
                result["ampdu_flags"] = flags
            else:
                result[name] = chunk

            cursor += size

    return result


def classify_direction(rt: dict) -> str:
    """
    Determine packet direction from Radiotap fields.

    OpenWifi produces three distinct Radiotap header formats:

      1. TX success (header ~28 B):
         - TSFT present but = 0
         - Flags, Rate, Channel, Signal, Noise, Antenna, MCS present
         - NO TX flags, NO RX flags
         → "tx"

      2. RX (header ~26 B):
         - TSFT present and non-zero
         - Flags (0x10 = FCS at end), Rate, Channel, Signal, Antenna
         - RX flags present (typically 0x0000)
         → "rx"

      3. TX fail (header ~13 B):
         - Rate, TX flags (0x0001 = Fail), data retries
         - Very minimal header, no TSFT
         → "tx_fail"

    Returns one of: "tx", "tx_fail", "rx", "unknown".
    """
    has_tx = "tx_flags" in rt
    has_rx = "rx_flags" in rt

    if has_tx:
        if rt["tx_flags"] & TX_FLAGS_FAIL:
            return "tx_fail"
        return "tx"

    if has_rx:
        return "rx"

    # OpenWifi successful TX: no TX/RX flags field present.
    # These typically have TSFT=0, Noise, MCS info.
    return "tx"


def rate_to_mbps(rate_val: int) -> str:
    """Convert Radiotap rate field (500 kbps units) to Mbps string."""
    return f"{rate_val * 0.5:.1f}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_mac(mac_str: str) -> bytes:
    """Parse a MAC address string into 6 bytes."""
    mac_str = mac_str.strip().replace("-", ":").lower()
    parts = mac_str.split(":")
    if len(parts) != 6:
        raise ValueError(f"Invalid MAC address: '{mac_str}'")
    return bytes(int(p, 16) for p in parts)


def mac_to_str(b: bytes) -> str:
    """Format 6 bytes as a colon-separated MAC address string."""
    return ":".join(f"{x:02x}" for x in b)


def get_frame_type_labels(fc: int):
    """Return (type_label, subtype_label) from a 802.11 Frame Control field."""
    ftype = (fc >> 2) & 0x3
    fsub  = (fc >> 4) & 0xF
    type_label = FRAME_TYPES.get(ftype, f"Type-{ftype}")
    sub_label  = FRAME_SUBTYPES.get(ftype, {}).get(fsub, f"{type_label}-{fsub}")
    return type_label, sub_label


def read_pcap_global_header(f):
    """Read and validate the pcap global header."""
    raw = f.read(PCAP_GLOBAL_HEADER_SIZE)
    if len(raw) < PCAP_GLOBAL_HEADER_SIZE:
        print("[!] File too short to be a valid pcap.", file=sys.stderr)
        sys.exit(1)

    magic = struct.unpack_from("<I", raw)[0]
    if magic == 0xa1b2c3d4:
        bo = "<"
    elif magic == 0xd4c3b2a1:
        bo = ">"
    else:
        print(f"[!] Unrecognised pcap magic: {magic:#010x}", file=sys.stderr)
        sys.exit(1)

    link_type = struct.unpack_from(f"{bo}I", raw, 20)[0]
    return bo, link_type


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------

def process_pcap(pcap_file: str, target_mac: bytes, csv_file: str,
                 summary: bool, direction_filter: str | None):
    print(f"[*] Input file       : {pcap_file}")
    print(f"[*] Target MAC       : {mac_to_str(target_mac)}")
    print(f"[*] Output CSV       : {csv_file}")
    if direction_filter:
        print(f"[*] Direction filter : {direction_filter}")

    try:
        f = open(pcap_file, "rb")
    except FileNotFoundError:
        print(f"[!] File not found: {pcap_file}", file=sys.stderr)
        sys.exit(1)

    with f:
        bo, link_type = read_pcap_global_header(f)

        if link_type != LINKTYPE_IEEE802_11_RADIOTAP:
            print(
                f"[!] Unexpected link type {link_type}. "
                f"Expected {LINKTYPE_IEEE802_11_RADIOTAP} (IEEE 802.11 + Radiotap).",
                file=sys.stderr,
            )
            sys.exit(1)

        rows           = []
        total_pkts     = 0
        pkt_idx        = 0
        prev_ts_ms     = None
        prev_mac_ts    = None
        tsft_present   = 0
        tsft_missing   = 0
        dir_counts     = {"tx": 0, "tx_fail": 0, "rx": 0, "unknown": 0}

        while True:
            hdr = f.read(PCAP_PKT_HEADER_SIZE)
            if len(hdr) < PCAP_PKT_HEADER_SIZE:
                break

            pkt_idx += 1
            ts_sec, ts_usec, incl_len, orig_len = struct.unpack(f"{bo}IIII", hdr)
            data = f.read(incl_len)
            total_pkts += 1

            # --- Radiotap header ---
            if len(data) < 4:
                continue
            rt_len = struct.unpack_from("<H", data, 2)[0]
            dot11  = data[rt_len:]

            # --- 802.11 frame ---
            # Need at least FC(2) + Duration(2) + 3×Addr(18) = 22 bytes
            if len(dot11) < 22:
                continue

            # Addr2 = Transmitter Address
            addr2 = dot11[10:16]
            if addr2 != target_mac:
                continue

            # --- Parse full Radiotap header ---
            rt = parse_radiotap(data)

            # --- Direction classification ---
            direction = classify_direction(rt)
            dir_counts[direction] += 1

            # Apply direction filter
            if direction_filter and direction != direction_filter:
                continue

            # --- Frame metadata ---
            fc          = struct.unpack_from("<H", dot11, 0)[0]
            addr1       = dot11[4:10]
            addr3       = dot11[16:22]
            ftype, fsub = get_frame_type_labels(fc)

            # --- Pcap timestamp ---
            ts_epoch = ts_sec + ts_usec / 1_000_000
            ts_ms    = round(ts_epoch * 1000, 3)
            delta_ms = round(ts_ms - prev_ts_ms, 3) if prev_ts_ms is not None else 0.0
            ts_utc   = datetime.fromtimestamp(ts_epoch, tz=timezone.utc).strftime(
                           "%Y-%m-%d %H:%M:%S.%f")
            prev_ts_ms = ts_ms

            # --- MAC timestamp (TSFT) ---
            mac_ts = rt.get("tsft")
            if mac_ts is not None:
                tsft_present += 1
                mac_delta = mac_ts - prev_mac_ts if prev_mac_ts is not None else 0
                prev_mac_ts = mac_ts
            else:
                tsft_missing += 1
                mac_delta = ""

            # --- Rate ---
            if "rate" in rt:
                data_rate = rate_to_mbps(rt["rate"])
            elif "mcs_index" in rt:
                data_rate = f"MCS{rt['mcs_index']}"
            else:
                data_rate = ""

            # --- Signal / Noise ---
            signal = rt.get("dbm_antsignal", "")
            noise  = rt.get("dbm_antnoise", "")

            # --- TX/RX flags and retries ---
            tx_flags_raw  = f"0x{rt['tx_flags']:04x}" if "tx_flags" in rt else ""
            rx_flags_raw  = f"0x{rt['rx_flags']:04x}" if "rx_flags" in rt else ""
            retries       = rt.get("data_retries", "")

            row = [
                pkt_idx,
                f"{ts_epoch:.6f}",
                f"{ts_ms:.3f}",
                f"{delta_ms:.3f}",
                mac_ts if mac_ts is not None else "",
                mac_delta,
                direction,
                tx_flags_raw,
                rx_flags_raw,
                retries,
                ts_utc,
                mac_to_str(addr2),
                mac_to_str(addr1),
                mac_to_str(addr3),
                ftype,
                fsub,
                data_rate,
                signal,
                noise,
                orig_len,
            ]
            rows.append(row)

            if summary:
                mac_ts_str = f"TSFT={mac_ts}" if mac_ts is not None else "TSFT=n/a"
                mac_d_str  = f"mac_Δ={mac_delta}µs" if mac_delta != "" else ""
                sig_str    = f"{signal}dBm" if signal != "" else ""
                noise_str  = f"N={noise}dBm" if noise != "" else ""
                retr_str   = f"retr={retries}" if retries != "" else ""
                print(
                    f"  [{pkt_idx:>6}] {ts_utc}  "
                    f"Δ={delta_ms:+.3f}ms  {mac_ts_str}  {mac_d_str}  "
                    f"[{direction:>7}] {tx_flags_raw or rx_flags_raw or '-':>8}  "
                    f"{retr_str:>7}  "
                    f"{mac_to_str(addr2)}->{mac_to_str(addr1)}  "
                    f"{ftype}/{fsub}  {data_rate}  {sig_str}  {noise_str}  {orig_len}B"
                )

    # --- Stats ---
    print()
    print(f"[+] Total packets in file : {total_pkts}")
    matched_total = sum(dir_counts.values())
    print(f"[+] Matched by MAC (all)  : {matched_total}")
    print(f"[+] Direction breakdown   : "
          f"tx={dir_counts['tx']}  "
          f"tx_fail={dir_counts['tx_fail']}  "
          f"rx={dir_counts['rx']}  "
          f"unknown={dir_counts['unknown']}")
    if direction_filter:
        print(f"[+] After direction filter: {len(rows)}  (filter={direction_filter})")
    else:
        print(f"[+] Rows in CSV           : {len(rows)}")
    print(f"[+] TSFT present / missing: {tsft_present} / {tsft_missing}")

    if not rows:
        print("[!] No packets matched the given criteria.")
        return

    # Inter-packet delta stats (pcap timestamps)
    deltas = [float(r[3]) for r in rows[1:]]
    if deltas:
        print()
        print("[*] Inter-packet delta statistics — pcap timestamp (ms):")
        print(f"    Min   : {min(deltas):.3f}")
        print(f"    Max   : {max(deltas):.3f}")
        print(f"    Mean  : {sum(deltas)/len(deltas):.3f}")

    # Inter-packet delta stats (MAC / TSFT)
    mac_deltas = [r[5] for r in rows[1:] if isinstance(r[5], int)]
    if mac_deltas:
        print()
        print("[*] Inter-packet delta statistics — MAC TSFT (µs):")
        print(f"    Min   : {min(mac_deltas)}")
        print(f"    Max   : {max(mac_deltas)}")
        print(f"    Mean  : {sum(mac_deltas)/len(mac_deltas):.1f}")

    # --- Frame type breakdown ---
    print()
    print("[*] Frame type breakdown:")
    breakdown: dict[str, int] = {}
    for r in rows:
        key = f"{r[14]}/{r[15]}"
        breakdown[key] = breakdown.get(key, 0) + 1
    for label, count in sorted(breakdown.items(), key=lambda x: -x[1]):
        print(f"    {label:<20}: {count}")

    # --- Direction × frame type breakdown ---
    print()
    print("[*] Direction × frame type breakdown:")
    dir_frame: dict[str, int] = {}
    for r in rows:
        key = f"{r[6]:>7} | {r[14]}/{r[15]}"
        dir_frame[key] = dir_frame.get(key, 0) + 1
    for label, count in sorted(dir_frame.items(), key=lambda x: -x[1]):
        print(f"    {label:<30}: {count}")

    # --- CSV export ---
    with open(csv_file, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)
    print()
    print(f"[+] CSV saved: {csv_file}  ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Extract TX packets (by Addr2 / Transmitter Address) from an "
            "IEEE 802.11 + Radiotap pcap file and export timestamps to CSV.\n\n"
            "Classifies each packet as tx / tx_fail / rx based on Radiotap\n"
            "TX flags (bit 15), RX flags (bit 14), and openwifi conventions."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Direction classification (openwifi):\n"
            "  tx       TX flags absent, or TX flags present with FAIL=0\n"
            "           (openwifi success: ~28B header with MCS/noise)\n"
            "  tx_fail  TX flags present with FAIL bit set\n"
            "           (~13B header, minimal fields)\n"
            "  rx       RX flags present\n"
            "           (~26B header with TSFT, signal, antenna)\n"
            "\n"
            "Examples:\n"
            "  python extract_tx_by_mac.py capture.pcap 00:00:44:33:22:5a\n"
            "  python extract_tx_by_mac.py capture.pcap 00:00:44:33:22:5a --csv out.csv\n"
            "  python extract_tx_by_mac.py capture.pcap 00:00:44:33:22:5a --summary\n"
            "  python extract_tx_by_mac.py capture.pcap 00:00:44:33:22:5a -d tx\n"
            "  python extract_tx_by_mac.py capture.pcap 00:00:44:33:22:5a -d tx_fail\n"
            "  python extract_tx_by_mac.py capture.pcap 00:00:44:33:22:5a -d rx\n"
        ),
    )
    parser.add_argument("pcap_file",   help="Path to input .pcap file")
    parser.add_argument("mac_address", help="Transmitter MAC address (e.g. 00:00:44:33:22:5a)")
    parser.add_argument("--csv",  "-c", metavar="FILE", default=None,
                        help="Output CSV filename (default: tx_<mac>.csv)")
    parser.add_argument("--summary", "-s", action="store_true",
                        help="Print a line per matched packet to stdout")
    parser.add_argument("--direction", "-d", metavar="DIR", default=None,
                        choices=["tx", "tx_fail", "rx", "unknown"],
                        help="Filter by direction: tx, tx_fail, rx, unknown "
                             "(default: include all)")

    args = parser.parse_args()

    try:
        target_mac = parse_mac(args.mac_address)
    except ValueError as e:
        print(f"[!] {e}", file=sys.stderr)
        sys.exit(1)

    csv_out = args.csv or f"tx_{args.mac_address.replace(':', '')}.csv"
    process_pcap(args.pcap_file, target_mac, csv_out, args.summary, args.direction)


if __name__ == "__main__":
    main()