"""The 28 letters in AHCD label order, and the label order used by Hijja."""
LETTERS = list("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")
NAMES = ["alef", "beh", "teh", "theh", "jeem", "hah", "khah", "dal", "thal", "reh", "zain", "seen", "sheen", "sad",
         "dad", "tah", "zah", "ain", "ghain", "feh", "qaf", "kaf", "lam", "meem", "noon", "heh", "waw", "yeh"]
HIJJA = list("ثتذزفحعطقملظبصشخهءيكرضسغانوجد")       # label 17 is the stand-alone hamza


def hijja_to_ahcd(label):
    """Class index in LETTERS, or -1 for hamza, which AHCD does not have."""
    c = HIJJA[label]
    return LETTERS.index(c) if c in LETTERS else -1


def normalise_word(w):
    """Map spelling variants to the 28 base letters (أإآ -> ا, ة -> ه, ى -> ي, ...)."""
    return "".join(c for c in w.translate(str.maketrans("أإآٱىةؤئ", "ااااي" + "هوي")) if c in LETTERS)
