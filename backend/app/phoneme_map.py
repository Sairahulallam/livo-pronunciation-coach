# Standard ARPAbet -> IPA mapping (stress digits stripped before lookup).
# Used so we can compare g2p_en's ARPAbet output against the IPA/espeak-style
# phoneme stream decoded by facebook/wav2vec2-lv-60-espeak-cv-ft on a common
# symbol set. This is an approximation, not a phonetically perfect alignment
# (documented as a known trade-off in the architecture doc).
ARPABET_TO_IPA = {
    "AA": "a", "AE": "æ", "AH": "ə", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "EH": "ɛ", "ER": "ɜ",
    "EY": "eɪ", "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "i",
    "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ",
    "OW": "oʊ", "OY": "ɔɪ", "P": "p", "R": "r", "S": "s", "SH": "ʃ",
    "T": "t", "TH": "θ", "UH": "ʊ", "UW": "u", "V": "v", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʒ",
}


def arpabet_to_ipa(phonemes):
    """Strip stress markers and map a list of ARPAbet phonemes to IPA symbols."""
    out = []
    for p in phonemes:
        stripped = "".join(ch for ch in p if not ch.isdigit())
        out.append(ARPABET_TO_IPA.get(stripped, stripped.lower()))
    return out
