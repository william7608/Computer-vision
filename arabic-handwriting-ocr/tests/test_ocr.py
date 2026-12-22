import cv2
import numpy as np
import pytest

from evaluate import distance
from ocr import LETTERS, binarize, load, normalise, read_word, segment, word_list
from ocr.alphabet import hijja_to_ahcd, normalise_word
from ocr.draw import shape
from ocr.reader import correct

NET, WORDS = load("models/joint.pt"), word_list("ocr/words_ar.txt")


@pytest.mark.parametrize("name,word", [("book", "كتاب"), ("egypt", "مصر"), ("sun", "شمس"), ("friend", "صديق")])
def test_sample_words(name, word):
    _, fixed, boxes, _ = read_word(NET, cv2.imread(f"samples/{name}.png", cv2.IMREAD_GRAYSCALE), WORDS)
    assert fixed == word and len(boxes) == len(word)


def test_blank_page_reads_nothing():
    assert read_word(NET, np.full((150, 300), 220, np.uint8), WORDS)[0] == ""


def test_dots_join_their_letter_and_order_is_right_to_left():
    ink = np.zeros((100, 220), np.uint8)
    cv2.rectangle(ink, (20, 40), (60, 60), 255, -1)
    cv2.rectangle(ink, (120, 40), (160, 60), 255, -1)
    cv2.circle(ink, (140, 75), 4, 255, -1)
    right, left = segment(ink)
    assert right[0] == 120 and right[3] >= 78 and left[0] == 20


def test_binarize_survives_uneven_light():
    img = np.tile(np.linspace(120, 240, 300), (100, 1)).astype(np.uint8)
    cv2.line(img, (30, 50), (270, 50), 20, 4)
    ink = binarize(img)
    assert ink[50, 35] and ink[50, 265] and (ink > 0).mean() < 0.1


def test_normalise_centres_the_letter():
    ink = np.zeros((80, 80), np.uint8)
    ink[5:45, 10:20] = 255
    ys, xs = np.nonzero(normalise(ink) > 60)
    assert abs(ys.mean() - 15.5) < 1 and abs(xs.mean() - 15.5) < 1 and np.ptp(ys) in (22, 23, 24)


def probabilities(word, sure=0.97):
    P = np.full((len(word), 28), (1 - sure) / 27)
    P[range(len(word)), [LETTERS.index(c) for c in word]] = sure
    return P


def test_word_list_fixes_a_near_miss_and_keeps_unknown_words():
    P = probabilities("ضمس")
    P[0, LETTERS.index("ش")] = 0.3
    assert correct(P, WORDS) == "شمس"
    assert correct(probabilities("قاهره"), WORDS) == "قاهره"


def test_labels_and_spelling():
    assert sorted({hijja_to_ahcd(k) for k in range(29)}) == list(range(-1, 28))
    assert normalise_word("مدرسة") == "مدرسه" and normalise_word("أحمد") == "احمد"


def test_shape_joins_letters():
    assert shape("باب") == "\ufe8f\ufe8e\ufe91"          # isolated beh, final alef, initial beh
    assert len(shape("سلام")) == 3                       # lam-alef is one sign


def test_edit_distance():
    assert distance("كتاب", "كتب") == 1 and distance("", "ab") == 2
