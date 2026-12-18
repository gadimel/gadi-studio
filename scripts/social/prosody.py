"""Gadi's speaking rules: pronunciation, word stress, pauses and focus.

Pipeline for one take of text (may contain *emphasis* markers):
  1. misaki (Kokoro's own G2P, Apache-2.0) turns words into Kokoro phonemes, POS-aware, so
     homographs are right ("read" now vs past, "record" noun vs verb, "live", "close").
  2. character.json lexicon overrides (brand names: Gadimel, Gadi, resume).
  3. Word stress is cross-checked with the CMU Pronouncing Dictionary: for every content word with a
     single CMU pronunciation and the same number of syllables, the primary stress is moved to the
     syllable CMU gives (e.g. misaki's ABsolutely -> absoLUTEly).
  4. Function words (the, your, to, is ...) never carry primary stress unless marked *word* or
     they close the clause, so sentence stress lands on the content words.
  5. spaCy (MIT) parses the sentence and plans short breath pauses (written as a comma for the
     TTS only; captions are untouched):
       - before a clause-joining conjunction (but, so, because, while, if, when ...)
       - after a fronted adverbial ("Before Monday | update your resume")
       - after a long subject ("People who check email all day | lose focus")
     Never closer than 3 words to another break.
  6. *emphasis* words get a primary stress mark (no vowel changes, so the word stays intact).

If misaki/spaCy are not installed, plan() returns None and the caller uses the old espeak path.
The same plan() is used by audio_qa.py to check that the planned pauses, stresses and question
intonation are actually heard in the rendered audio.
"""
import re

FUNCTION_WORDS = {
    "the", "a", "an", "to", "of", "for", "and", "or", "but", "in", "on", "at", "by", "with", "from", "as",
    "your", "my", "our", "their", "his", "her", "its", "is", "are", "was", "were", "be", "been", "am",
    "do", "does", "did", "have", "has", "had", "can", "will", "would", "should", "could", "it", "you",
    "we", "they", "he", "she", "them", "us", "me", "him", "that", "than", "so", "if", "just",
}
FUNCTION_POS = {"DET", "ADP", "AUX", "PRON", "CCONJ", "SCONJ", "PART"}
CLAUSE_JOINERS = {"but", "so", "because", "while", "although", "though", "unless", "until", "since",
                  "when", "if", "before", "after", "and", "or", "whereas"}
QUESTION_STARTERS = {"do", "does", "did", "is", "are", "was", "were", "can", "could", "will", "would",
                     "should", "have", "has", "had", "am", "shall", "may", "might", "must"}
WH_WORDS = {"what", "what's", "why", "how", "how's", "when", "where", "where's", "who", "who's", "which", "whose", "whom"}
# misaki writes American diphthongs and affricates as single symbols
MISAKI_MAP = [("eɪ", "A"), ("aɪ", "I"), ("oʊ", "O"), ("aʊ", "W"), ("ɔɪ", "Y"), ("dʒ", "ʤ"), ("tʃ", "ʧ")]
VOWELS = "AIOWYaeiouæɐɑɒɔəɘɚɛɜɝɞɤɨɪɯɵɶʉʊʌʏᵻᵊ"
MIN_GAP = 3


def split_words(text):
    """Whitespace words with emphasis flags; markers removed. '*two words*' marks both."""
    words, emph, inside = [], [], False
    for w in text.split():
        st, en = w.startswith("*"), w.rstrip(".,!?;:\"'").endswith("*")
        emph.append(inside or st)
        inside = (inside or st) and not en
        words.append(w.replace("*", ""))
    return words, emph


def core(w):
    return re.sub(r"[^A-Za-z'-]", "", w)


def sentences(words):
    """Split whitespace words into sentences: list of (first_index, last_index)."""
    out, st = [], 0
    for i, w in enumerate(words):
        if w.rstrip("\"')*")[-1:] in ".!?" or i == len(words) - 1:
            out.append((st, i))
            st = i + 1
    return out


def question_kind(text):
    """'yn' for yes/no questions (should rise), 'wh' for wh-questions (usually fall), else None."""
    t = text.replace("*", "").strip()
    if not t.endswith("?"):
        return None
    last = re.split(r"(?<=[.!?])\s+", t)[-1]
    first = core(last.split()[0]).lower() if last.split() else ""
    # wh-questions fall; everything else rises: "Does it…?", "Can you…?" and also elliptical /
    # declarative questions like "Phone in your hand?" or "You too?"
    return "wh" if first in WH_WORDS else "yn"


def _nuclei(ph):
    return [m.start() for m in re.finditer(f"[{VOWELS}]+", ph)]


def _set_primary(ph, k):
    """Move the primary stress of a single word's phonemes to its k-th vowel nucleus."""
    base = ph.replace("ˈ", "").replace("ˌ", "")
    nu = _nuclei(base)
    if k >= len(nu):
        return ph
    i = nu[k]
    return base[:i] + "ˈ" + base[i:]


def _demote(ph):
    return ph.replace("ˈ", "ˌ") if "ˈ" in ph else ph


def _emphasise(ph):
    if "ˈ" in ph:
        return ph
    if "ˌ" in ph:
        return ph.replace("ˌ", "ˈ", 1)
    nu = _nuclei(ph)
    i = nu[0] if nu else 0
    return ph[:i] + "ˈ" + ph[i:]


class Prosody:
    def __init__(self, lexicon_ipa=None, vocab=None):
        from misaki import en
        try:
            from misaki import espeak
            fb = espeak.EspeakFallback(british=False)
        except Exception:
            fb = None
        self.g2p = en.G2P(trf=False, british=False, fallback=fb)
        import spacy
        self.nlp = spacy.load("en_core_web_sm")
        try:
            import cmudict
            self.cmu = cmudict.dict()
        except Exception:
            self.cmu = {}
        self.vocab = set(vocab) if vocab else None
        self.lex = {}
        for w, ipa in (lexicon_ipa or {}).items():
            for a, b in MISAKI_MAP:
                ipa = ipa.replace(a, b)
            self.lex[w.lower()] = ipa

    # ---------------------------------------------------------------- analysis
    def pauses(self, words):
        """Word indices AFTER which a breath pause is planned (only where no punctuation already)."""
        plain = " ".join(words)
        doc = self.nlp(plain)
        starts, pos = [], 0                   # char offset of every whitespace word
        for w in words:
            starts.append(pos)
            pos += len(w) + 1
        def widx(tok):
            j = 0
            while j + 1 < len(starts) and starts[j + 1] <= tok.idx:
                j += 1
            return j
        cand = set()
        for tok in doc:
            low = tok.lower_
            # 1. before a conjunction that opens a new clause
            if low in CLAUSE_JOINERS and tok.dep_ in ("cc", "mark") and tok.i > 0:
                head = tok.head
                clause = head.pos_ in ("VERB", "AUX") or head.dep_ in ("advcl", "conj", "ccomp")
                if low in ("and", "or"):
                    clause = head.pos_ in ("VERB", "AUX") and any(c.dep_ in ("nsubj", "nsubjpass") for c in head.children)
                if clause:
                    cand.add(widx(tok) - 1)
            # 2. fronted adverbial before the subject of the main verb; 3. long subject
            if tok.dep_ == "ROOT":
                subj = [c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")]
                if subj:
                    s = subj[0]
                    front = [c for c in tok.children if c.i < s.left_edge.i and c.dep_ in ("advcl", "prep", "npadvmod", "advmod")]
                    for f in front:
                        span = list(f.subtree)
                        if len(span) >= 3:
                            cand.add(widx(span[-1]))
                    sub = list(s.subtree)
                    if len(sub) >= 5 and s.right_edge.i + 1 < len(doc) and s.right_edge.i < tok.i:
                        cand.add(widx(sub[-1]))
        out, last = [], -1
        punct_after = {i for i, w in enumerate(words) if w[-1:] in ".,!?;:—-"}
        breaks = sorted(punct_after)
        for i in sorted(cand):
            if i < 0 or i >= len(words) - 1 or i in punct_after:
                continue
            prev_break = max([b for b in breaks + out if b < i], default=-1)
            next_break = min([b for b in breaks + out if b > i], default=len(words) - 1)
            if i - prev_break >= MIN_GAP and next_break - i >= MIN_GAP:
                out.append(i)
        return sorted(out)

    def function_words(self, words):
        """Indices of unstressable function words (by spaCy POS and the word list)."""
        doc = self.nlp(" ".join(words))
        starts, pos = [], 0
        for w in words:
            starts.append(pos)
            pos += len(w) + 1
        out = set()
        for tok in doc:
            if tok.pos_ in FUNCTION_POS and tok.lower_ in FUNCTION_WORDS and tok.dep_ != "neg":
                j = max(k for k, s in enumerate(starts) if s <= tok.idx)
                if core(words[j]).lower() == tok.lower_:
                    out.add(j)
        return out

    # ---------------------------------------------------------------- phonemes
    def _word_phonemes(self, words):
        """misaki phonemes per whitespace word (+ rating of the least certain token)."""
        plain = " ".join(words)
        _, tokens = self.g2p(plain)
        per, rating, i = [""] * len(words), [5] * len(words), 0
        for t in tokens:
            if i >= len(words):
                break
            ph = t.phonemes if t.phonemes is not None else ""
            per[i] += ph
            r = getattr(getattr(t, "_", None), "rating", None) or getattr(t, "rating", None) or 1
            if re.search(r"[A-Za-z]", t.text):
                rating[i] = min(rating[i], r)
            if t.whitespace:
                i += 1
        if any(re.search(r"[A-Za-z0-9]", w) and not re.search(f"[{VOWELS}]", p) for w, p in zip(words, per)):
            return None, None                 # tokenisation drifted: let the caller use the old path
        return per, rating

    def plan(self, text):
        words, emph = split_words(text)
        if not words:
            return {"phonemes": "", "pauses": [], "focus": [], "question": None, "changes": []}
        per, rating = self._word_phonemes(words)
        if per is None:
            return None
        fwords = self.function_words(words)
        pauses = self.pauses(words)
        changes = []
        clause_end = {i for i, w in enumerate(words) if w[-1:] in ".,!?;:"} | {len(words) - 1} | set(pauses)
        out = []
        for i, (w, ph) in enumerate(zip(words, per)):
            c = core(w).lower()
            tail = "".join(ch for ch in ph if ch in ".,!?;:—…\"")
            body = "".join(ch for ch in ph if ch not in ".,!?;:—…\"").strip()
            if c in self.lex:
                body = self.lex[c]
            elif c in self.cmu and len(self.cmu[c]) == 1 and "ˈ" in body and c not in FUNCTION_WORDS:
                stress = [int(p[-1]) for p in self.cmu[c][0] if p[-1].isdigit()]
                if 1 in stress and len(_nuclei(body.replace("ˈ", "").replace("ˌ", ""))) == len(stress):
                    k = stress.index(1)
                    fixed = _set_primary(body, k)
                    if fixed != body:
                        changes.append({"word": w, "from": body, "to": fixed, "why": "CMU stress"})
                        body = fixed
            if emph[i]:
                body = _emphasise(body)
            elif i in fwords and i not in clause_end and "ˈ" in body:
                body = _demote(body)
            if not tail and w[-1:] in ".,!?;:":
                tail = w[-1]
            if i in pauses and not tail:
                tail = ","
            out.append(body + tail)
        ph = " ".join(x for x in out if x)
        if self.vocab:
            missing = sorted(set(ch for ch in ph if ch not in self.vocab and ch != " "))
            if missing:
                changes.append({"dropped_symbols": missing})
                ph = "".join(ch for ch in ph if ch in self.vocab or ch == " ")
        return {"phonemes": ph, "pauses": pauses, "focus": [i for i, e in enumerate(emph) if e],
                "function_words": sorted(fwords), "question": question_kind(text), "changes": changes}


_shared = None


def get(lexicon_ipa=None, vocab=None):
    """Shared instance, or None when misaki/spaCy are unavailable (caller falls back to espeak)."""
    global _shared
    if _shared is None:
        try:
            _shared = Prosody(lexicon_ipa, vocab)
        except Exception as e:  # noqa: BLE001
            print("prosody unavailable, using espeak path:", repr(e))
            _shared = False
    return _shared or None
