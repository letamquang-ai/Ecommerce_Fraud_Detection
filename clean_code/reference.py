"""Reference lists the cleaning maps raw values onto.

Provinces: the 34 provinces in force since 1 July 2025 and the provinces each
one absorbed (Resolution 202/2025/QH15 of the National Assembly). Categories:
the standard values of the data dictionary and the spellings seen in the raw
file for each of them.
"""

from __future__ import annotations

import re
import unicodedata

# new province: provinces merged into it
PROVINCE_MERGERS = {
    "Hà Nội": [],
    "TP. Hồ Chí Minh": ["Bình Dương", "Bà Rịa - Vũng Tàu"],
    "Hải Phòng": ["Hải Dương"],
    "Đà Nẵng": ["Quảng Nam"],
    "Cần Thơ": ["Sóc Trăng", "Hậu Giang"],
    "Huế": [],
    "Thanh Hóa": [],
    "Nghệ An": [],
    "Hà Tĩnh": [],
    "Quảng Ninh": [],
    "Lạng Sơn": [],
    "Cao Bằng": [],
    "Lai Châu": [],
    "Điện Biên": [],
    "Sơn La": [],
    "Tuyên Quang": ["Hà Giang"],
    "Lào Cai": ["Yên Bái"],
    "Thái Nguyên": ["Bắc Kạn"],
    "Phú Thọ": ["Vĩnh Phúc", "Hòa Bình"],
    "Bắc Ninh": ["Bắc Giang"],
    "Hưng Yên": ["Thái Bình"],
    "Ninh Bình": ["Hà Nam", "Nam Định"],
    "Quảng Trị": ["Quảng Bình"],
    "Quảng Ngãi": ["Kon Tum"],
    "Gia Lai": ["Bình Định"],
    "Khánh Hòa": ["Ninh Thuận"],
    "Lâm Đồng": ["Đắk Nông", "Bình Thuận"],
    "Đắk Lắk": ["Phú Yên"],
    "Đồng Nai": ["Bình Phước"],
    "Tây Ninh": ["Long An"],
    "Vĩnh Long": ["Bến Tre", "Trà Vinh"],
    "Đồng Tháp": ["Tiền Giang"],
    "Cà Mau": ["Bạc Liêu"],
    "An Giang": ["Kiên Giang"],
}
PROVINCES = list(PROVINCE_MERGERS)

# Common names of the two largest cities that are not the official name.
PROVINCE_ALIASES = {"hcm": "TP. Hồ Chí Minh", "hanoi": "Hà Nội"}

# standard value: spellings seen in the raw file (compared after case folding)
CATEGORIES = {
    "channel": {"app": ["app", "mobile_app"], "web": ["web", "website"]},
    "os": {"Android": ["android", "android os"], "iOS": ["ios", "iphone os"],
           "Windows": ["windows", "win"], "macOS": ["macos", "mac os x"]},
    "browser": {"Chrome": ["chrome", "google chrome"], "Cốc Cốc": ["cốc cốc", "coc coc", "coccoc"],
                "Edge": ["edge", "microsoft edge"], "Safari": ["safari"],
                "Firefox": ["firefox", "mozilla firefox"]},
}


def strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


_PREFIX = re.compile(r"^(tinh|thanh pho|tp\.?)\s*")


def province_key(s: str) -> str:
    """Spelling-blind key: no accents, lower case, no 'Tỉnh'/'TP.' prefix, no 'City' suffix."""
    k = strip_accents(s).lower().strip()
    k = _PREFIX.sub("", k)
    k = re.sub(r"\s+city$", "", k)
    return re.sub(r"\s+", " ", k).strip()


def province_lookup() -> dict[str, tuple[str, str]]:
    """Key -> (current province, how it was matched: 'current' or 'pre_merger')."""
    table: dict[str, tuple[str, str]] = {}
    for new, olds in PROVINCE_MERGERS.items():
        table[province_key(new)] = (new, "current")
        for old in olds:
            table[province_key(old)] = (new, "pre_merger")
    for k, new in PROVINCE_ALIASES.items():
        table[k] = (new, "current")
    if len(table) != len(PROVINCES) + sum(map(len, PROVINCE_MERGERS.values())) + len(PROVINCE_ALIASES):
        raise AssertionError("two province names share one key")
    return table
