"""Word boundaries and meaning-preserving token re-splits for byte-level BPE tokenizers."""

import random
from transformers.convert_slow_tokenizer import bytes_to_unicode

BYTE_OF = {symbol: value for value, symbol in bytes_to_unicode().items()}
SPACES = frozenset(b" \t\n\r\x0b\x0c")


# Mengembalikan byte asli tiap token; token khusus tidak mempunyai byte teks.
def token_bytes(tokenizer, input_ids):
    special = set(tokenizer.all_special_ids)
    result = []
    for index in input_ids:
        symbols = tokenizer.convert_ids_to_tokens(int(index))
        if int(index) in special or any(symbol not in BYTE_OF for symbol in symbols):
            result.append(None)
        else:
            result.append(bytes(BYTE_OF[symbol] for symbol in symbols))
    return result


# Menandai kata berspasi (eojeol) dari byte, sehingga hasilnya tidak bergantung pada batas token.
def word_layout(pieces):
    """Return per-token word index and per-token character count of that word.

    A word is a run of whitespace followed by a run of non-whitespace. A token belongs to
    the word that holds its first byte. Characters are counted by UTF-8 lead bytes.
    """
    word_ids, counts, word, previous_space = [], [], -1, None
    for piece in pieces:
        if piece is None or not piece:
            word += 1
            counts.append(1)
            word_ids.append(word)
            previous_space = None
            continue
        first = None
        for value in piece:
            space = value in SPACES
            if previous_space is None or (space and not previous_space):
                word += 1
                counts.append(0)
            if first is None:
                first = word
            if not space and value & 0xC0 != 0x80:
                counts[word] += 1
            previous_space = space
        word_ids.append(first)
    return word_ids, [max(1, counts[index]) for index in word_ids]


# Mencari pemisahan token pada batas karakter; kedua potongan harus ada di kosakata.
def split_choices(piece, vocabulary):
    if piece is None or piece[-1:] in (b" ", b"\n"):
        return []
    lead = len(piece) - len(piece.lstrip(bytes(SPACES)))
    choices = []
    for cut in range(lead + 1, len(piece)):
        if piece[cut] & 0xC0 == 0x80:
            continue
        left, right = vocabulary.get(piece[:cut]), vocabulary.get(piece[cut:])
        if left is not None and right is not None:
            choices.append((left, right))
    return choices


# Membuat peta byte ke ID sekali saja untuk pencarian potongan token.
def byte_vocabulary(tokenizer):
    special = set(tokenizer.all_special_ids)
    result = {}
    for symbols, index in tokenizer.get_vocab().items():
        if index not in special and all(symbol in BYTE_OF for symbol in symbols):
            result[bytes(BYTE_OF[symbol] for symbol in symbols)] = index
    return result


# Memecah ulang sebagian token teks tanpa mengubah satu byte pun dari kalimat asli.
def resplit(input_ids, pieces, allowed, vocabulary, *, rate, seed):
    if not 0 < rate <= 1:
        raise ValueError("rate must be in (0, 1]")
    if not len(input_ids) == len(pieces) == len(allowed):
        raise ValueError("ids, pieces and allowed must have equal length")
    chooser = random.Random(seed)
    output, changed = [], 0
    for index, piece, permitted in zip(input_ids, pieces, allowed):
        choices = split_choices(piece, vocabulary) if permitted else []
        if choices and chooser.random() < rate:
            output.extend(chooser.choice(choices))
            changed += 1
        else:
            output.append(int(index))
    return output, changed
