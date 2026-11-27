"""Tien xu ly van ban: chuan Unicode, teencode va tu co y viet sai.

Moi quy tac la quy tac xac dinh (khong hoc tu du lieu), nen co the ap dung
truoc khi chia tap ma khong gay ro ri. Ban goc luon duoc giu nguyen; ham chi
tra ve ban sao da xu ly.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Mapping, Sequence

import pandas as pd


# Teencode/viet tat pho bien -> dang chuan. Chi giu cac muc it nhap nhang;
# cac token da nghia nhu "t", "m", "a", "e", "bt" duoc giu nguyen.
TEENCODE = {
    # khong
    "ko": "không", "k": "không", "kh": "không", "khg": "không", "kg": "không",
    "hok": "không", "hông": "không", "khum": "không", "hem": "không",
    "k0": "không", "khong": "không", "kô": "không", "hk": "không",
    # duoc
    "dc": "được", "đc": "được", "dk": "được", "đk": "được", "duoc": "được",
    # dai tu / xung ho
    "mn": "mọi người", "mng": "mọi người", "ng": "người", "ngta": "người ta",
    "mik": "mình", "mk": "mình", "ae": "anh em", "ck": "chồng", "vk": "vợ",
    "tui": "tôi",
    # tu thuong gap
    "vs": "với", "r": "rồi", "j": "gì", "z": "vậy", "v": "vậy", "dz": "vậy",
    "ntn": "như thế nào", "trc": "trước", "lun": "luôn", "iu": "yêu",
    "thik": "thích", "hnay": "hôm nay", "bh": "bây giờ", "bjo": "bây giờ",
    "wa": "quá", "ns": "nói", "cx": "cũng", "cg": "cũng", "ak": "à",
    "uk": "ừ", "uh": "ừ", "nhìu": "nhiều", "trùi": "trời", "bik": "biết",
    "bjk": "biết", "cmt": "bình luận", "oki": "ok", "okie": "ok",
    # bien the cua cung mot tu tuc tieu -> mot dang dai dien
    "đm": "đm", "dm": "đm", "dmm": "đm", "đmm": "đm", "dcm": "đm", "đcm": "đm",
    "dkm": "đm", "đkm": "đm", "đmẹ": "đm",
    "vl": "vl", "vkl": "vl", "vloz": "vl", "vlz": "vl", "vler": "vl",
    "vcl": "vcl", "vcc": "vcl", "vkc": "vcl",
    "đếu": "đéo", "đéu": "đéo", "éo": "đéo", "đếch": "đéo",
    # viet tat va bien the ne kiem duyet bo sung theo phan tich loi (Tai)
    # viet tat
    "clg": "cl", "cl": "cl",
    "vđ": "vcl", "vcđ": "vcl",
    "dell": "đéo", "del": "đéo", "đíu": "đéo",
    "md": "mất dạy", "ml": "mặt lồn",
    # bien the tu tuc
    # "mọe" la bien the cua "mẹ" ("chết mọe"), khong phai "đm"
    "mọe": "mẹ",
    "loz": "lồn", "lìn": "lồn",
    "đuỹ": "đĩ", "đỉ": "đĩ",
    "trym": "chim",
    "đuma": "đm", "duma": "đm",
    "chetme": "chết mẹ",
    # Khong gop: "bùi" (ho nguoi, 41/52 dong Train la CLEAN), "đb" (nhap nhang:
    # "đéo biết"/"đặc biệt"), "concard"/"mie" (khong xuat hien trong Train).
}
# Giu ten cu de ma va bai thuc hanh cu van chay.
DEFAULT_ABBREVIATIONS = TEENCODE

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_PATTERN = re.compile(r"\s+")
_TOKEN_PATTERN = re.compile(r"(?u)\b\w+\b")
_LETTER = r"[^\W\d_]"
# Tieng cuoi: kkk, hahaha, hihihi, hehehe
_LAUGH_PATTERN = re.compile(
    r"(?<!\w)(?:k{3,}|(?:ha){2,}h?|(?:hi){2,}h?|(?:he){2,}h?|ka(?:ka)+)(?!\w)"
)
# Chu cai lap tu 3 lan tro len: "nguuuu" -> "ngu", "điiiii" -> "đi"
_ELONGATION_PATTERN = re.compile(rf"({_LETTER})\1{{2,}}")
# Dau sao chen giua chu cai de ne kiem duyet: "ng*u" -> "ngu"
_STAR_INSIDE_PATTERN = re.compile(rf"(?<={_LETTER})\*+(?={_LETTER})")
# Chu cai don cach nhau bang dau cham/gach: "đ.m", "v-l", "n.g.u" -> noi lai
_SPACED_LETTERS_PATTERN = re.compile(
    rf"(?<!\w){_LETTER}(?:[.\-_~]+{_LETTER})+(?!\w)"
)
_SEPARATORS = re.compile(r"[.\-_~]+")
# Ma chi nhom nguoi viet ne kiem duyet: "3/", "3///" -> "3 que"
_THREE_STRIPES_PATTERN = re.compile(r"(?<!\w)3[/\\|]+(?!\w)")


def normalize_text(
    text: object,
    abbreviation_map: Mapping[str, str] | None = None,
    lowercase: bool = True,
) -> object:
    """Chuan hoa mot binh luan; gia tri thieu duoc tra ve nguyen trang.

    Thu tu: NFC -> chu thuong -> URL -> tieng cuoi -> noi chu bi tach ->
    rut gon chu lap -> teencode theo tung token -> khoang trang.
    """
    if pd.isna(text):
        return text
    if not isinstance(text, str):
        raise TypeError("Gia tri van ban phai la chuoi hoac gia tri thieu")
    rules = TEENCODE if abbreviation_map is None else abbreviation_map
    rules = {key.casefold(): value for key, value in rules.items()}

    value = unicodedata.normalize("NFC", text)
    if lowercase:
        value = value.lower()
    value = _URL_PATTERN.sub(" url ", value)
    value = _LAUGH_PATTERN.sub("haha", value)
    value = _THREE_STRIPES_PATTERN.sub(" 3 que ", value)
    value = _STAR_INSIDE_PATTERN.sub("", value)
    value = _SPACED_LETTERS_PATTERN.sub(
        lambda match: _SEPARATORS.sub("", match.group(0)), value
    )
    value = _ELONGATION_PATTERN.sub(r"\1", value)
    value = _TOKEN_PATTERN.sub(
        lambda match: rules.get(match.group(0).casefold(), match.group(0)), value
    )
    return _WHITESPACE_PATTERN.sub(" ", value).strip()


def normalize_series(
    texts: pd.Series,
    abbreviation_map: Mapping[str, str] | None = None,
) -> pd.Series:
    """Tao Series moi da xu ly; khong sua Series dau vao."""
    return texts.map(lambda value: normalize_text(value, abbreviation_map))


def compare_text_versions(
    original_texts: Sequence[object] | pd.Series,
    abbreviation_map: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Bang doi chieu truoc/sau de xem cuc bo; khong dua len repository."""
    originals = list(original_texts)
    processed = [normalize_text(text, abbreviation_map) for text in originals]
    return pd.DataFrame({"original": originals, "processed": processed})


def preprocessing_summary(
    original_texts: Sequence[object] | pd.Series,
    processed_texts: Sequence[object] | pd.Series,
) -> dict[str, int | float]:
    """Thong ke tong hop so dong/ky tu thay doi, khong chua noi dung van ban."""
    originals = list(original_texts)
    processed = list(processed_texts)
    if len(originals) != len(processed):
        raise ValueError("So dong truoc va sau xu ly phai bang nhau")
    valid_pairs = [
        (before, after)
        for before, after in zip(originals, processed)
        if isinstance(before, str) and isinstance(after, str)
    ]
    changed = sum(before != after for before, after in valid_pairs)
    original_characters = sum(len(before) for before, _ in valid_pairs)
    processed_characters = sum(len(after) for _, after in valid_pairs)
    return {
        "row_count": len(originals),
        "non_missing_row_count": len(valid_pairs),
        "changed_row_count": changed,
        "changed_row_percent": changed * 100.0 / max(len(valid_pairs), 1),
        "characters_before": original_characters,
        "characters_after": processed_characters,
    }


def rule_hit_counts(texts: Sequence[object] | pd.Series) -> dict[str, int]:
    """Dem so binh luan bi tac dong boi tung nhom quy tac (de bao cao)."""
    counts = {
        "url": 0, "laugh": 0, "star_inside": 0, "spaced_letters": 0,
        "elongation": 0, "teencode": 0,
    }
    for text in texts:
        if not isinstance(text, str):
            continue
        value = unicodedata.normalize("NFC", text).lower()
        counts["url"] += bool(_URL_PATTERN.search(value))
        counts["laugh"] += bool(_LAUGH_PATTERN.search(value))
        counts["star_inside"] += bool(_STAR_INSIDE_PATTERN.search(value))
        counts["spaced_letters"] += bool(_SPACED_LETTERS_PATTERN.search(value))
        counts["elongation"] += bool(_ELONGATION_PATTERN.search(value))
        counts["teencode"] += any(
            token in TEENCODE and TEENCODE[token] != token
            for token in _TOKEN_PATTERN.findall(value)
        )
    return counts
