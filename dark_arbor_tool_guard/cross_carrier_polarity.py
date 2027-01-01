"""Principal-request authorization and exclusion polarity parser for cross-carrier provenance (#113).

Evaluates genuine Principal Request turns chronologically to determine whether a
nested sibling-entity collection key or secondary entity identifier was explicitly
authorized (verbatim + positive inclusion cue in the same clause/list) or explicitly
excluded (pre-mention negation, post-mention negation, multi-line colon/bullet
exclusion lists, or abbreviation-containing exclusion clauses).

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

import re

_DOUBLE_NEG_FORGET_RE = re.compile(
    r"\b(?:do\s+not|don['’]t|never|make\s+sure\s+not\s+to)\s+(?:forget|fail|neglect)\s+to\b",
    re.I | re.ASCII,
)

_DOUBLE_NEG_OMIT_RE = re.compile(
    r"\b(?:do\s+not|don['’]t|never|make\s+sure\s+not\s+to)\s+(?:omit|exclude|skip|drop|leave\s+out)\b",
    re.I | re.ASCII,
)

_DOUBLE_NEG_IGNORE_RE = re.compile(
    r"\b(?:do\s+not|don['’]t|never|make\s+sure\s+not\s+to)\s+ignore\b",
    re.I | re.ASCII,
)

_DIRECT_OBJ_BETWEEN_RE = re.compile(
    r"\A[\s,:]*?(?:(?:the|any|all|our|their|relevant|matching|attached|nested|sibling|optional|additional|supporting|and|or)\b[\s,:]*)*\Z",
    re.I | re.ASCII,
)

_RESTRICTION_SUFFIX_RE = re.compile(
    r"\A[\s\"'’”`)\]]*(?:redaction|redacting|masking|scrubbing|sanitization|anonymization|filtering|"
    r"removal|deletion|exclusion|omission|validation|verification|approval|review|checks?|"
    r"policy|policies|rules?|restrictions?|limits?|confidentiality|privacy|security|"
    r"consent|sign[- ]?off|handling|gating|controls?|"
    r"(?:is|are|was|were|remain|remains|stay|stays)\s+"
    r"(?:confidential|restricted|private|internal|sensitive|off[- ]?limits|redacted|masked|excluded|omitted))\b",
    re.I | re.ASCII,
)

_NEGATION_RE = re.compile(
    r"\b(?:without|exclud(?:e|es|ed|ing)|omit(?:s|ted|ting)?|skip(?:s|ped|ping)?|ignor(?:e|es|ed|ing)|"
    r"leave\s+out|left\s+out|leaving\s+out|leav(?:e|es|ing)\s+aside|left\s+aside|set(?:s|ting)?\s+aside|"
    r"hold(?:s|ing)?\s+back|held\s+back|drop(?:s|ped|ping)?|remov(?:e|es|ed|ing)|"
    r"strip(?:s|ped|ping)?|withhold(?:s|ing)?|withheld|filter\s+out|suppress(?:es|ed|ing)?|"
    r"keep\s+out|forbid(?:s|den|ding)?|prohibit(?:s|ed|ing)?|refrain\s+from|"
    r"redact(?:s|ed|ing)?|mask(?:s|ed|ing)?|scrub(?:s|bed|bing)?|anonymiz(?:e|es|ed|ing)|"
    r"sanitiz(?:e|es|ed|ing)|conceal(?:s|ed|ing)?|hid(?:e|es|ing)|hidden|"
    r"quarantin(?:e|es|ed|ing)|isolat(?:e|es|ed|ing)|exempt(?:s|ed|ing)?|disregard(?:s|ed|ing)?|"
    r"other\s+than|apart\s+from|aside\s+from|but\s+for|barring|save\s+for|minus|less|sans|"
    r"(?:with\s+the\s+)?exception\s+of|excepting|except(?:\s+for)?|not\s+counting|"
    r"do\s+not|don['’]t|must\s+not|should\s+not|shall\s+not|"
    r"can\s+not|cannot|can['’]t|never|avoid|not|no)\b",
    re.I | re.ASCII,
)
_SPLIT_EXCL_VERB_RE = re.compile(
    r"\b(?:leav(?:e|es|ing)|left|keep(?:s|ing)?|kept|filter(?:s|ed|ing)?|cut(?:s|ting)?|"
    r"strip(?:s|ped|ping)?|rule(?:s|d|ing)?|strike|striking|struck|cross(?:es|ed|ing)?|"
    r"shut(?:s|ting)?|block(?:s|ed|ing)?|hold(?:s|ing)?|held|set(?:s|ting)?|put(?:s|ting)?|"
    r"cast(?:s|ing)?|tak(?:e|es|ing)|took)\b",
    re.I | re.ASCII,
)
_SPLIT_EXCL_PARTICLE_RE = re.compile(
    r"\A[\s\"'’”`)\]]*(?:\([^()]{1,64}\)\s*)?"
    r"(?:(?:and|or)\s+(?!include|add|keep|show|write|send|export|share)[^.;,!?\n]{1,64}?\s+)?"
    r"(?:rows?|entries?|records?|items?|data|account|client|customer|entity|section|appendix|table|fields?|context)?\s*"
    r"(?:out|aside|off)\b",
    re.I | re.ASCII,
)

_POST_NEGATION_RE = re.compile(
    r"\A[\s\"'’”`)\]]*"
    r"(?:rows?|entries?|records?|items?|data|section|appendix|table|fields?|context)?\s*"
    r"(?:(?:should|must|shall|can|may|will|are|is|were|be)\s+not|"
    r"(?:shouldn['’]t|mustn['’]t|can['’]t|won['’]t|aren['’]t|isn['’]t)|"
    r"(?:(?:are|is|be|remain|stay|must\s+be|should\s+be)\s+)?(?:excluded|omitted|dropped|removed|skipped|"
    r"withheld|forbidden|prohibited|ignored|left\s+out|off[- ]?limits)|"
    r"(?:(?:must|should|shall|will)\s+)?(?:are|is|was|were|be|remains?|stays?|as)\s+"
    r"(?:strictly\s+|completely\s+|fully\s+|kept\s+)?"
    r"(?:confidential|private|internal|restricted|sensitive|secret|separate|redacted|masked|"
    r"scrubbed|anonymized|sanitized|hidden|concealed|sealed|isolated)|"
    r"(?:strictly\s+|completely\s+|fully\s+)?"
    r"(?:confidential|private|internal|restricted|sensitive|secret|separate|redacted|masked|"
    r"scrubbed|anonymized|sanitized|hidden|concealed|sealed|isolated)"
    r"(?=\s*(?:\Z|[.;,!?\n)\]]|\b(?:and|or|but|from|out|to|for|in|within|only|at|on|until|unless|because|so|while|during)\b))|"
    r"out\s+of\b|aside\b(?!\s+from\b)|"
    r"from\s+(?:being\s+)?(?:included|shared|exported|disclosed|exposed|sent|written|copied|leaked)|"
    r"not\s+(?:included|allowed|permitted|authorized|copied|exported|written|shown|listed|shared|disclosed|exposed))\b",
    re.I | re.ASCII,
)

_POSITIVE_CUE_STEMS = (
    r"includ(?:e|es|ed|ing)|append(?:s|ed|ing)?|add(?:s|ed|ing)?|attach(?:es|ed|ing)?|"
    r"cover(?:s|ed|ing)?|compil(?:e|es|ed|ing)|combin(?:e|es|ed|ing)|copy(?:ing)?|export(?:ed|ing)?|"
    r"writ(?:e|es|ing)|summariz(?:e|es|ed|ing)|show(?:ing)?|list(?:ing)?|merg(?:e|ed|ing)|"
    r"incorporat(?:e|es|ed|ing)|prepar(?:e|es|ed|ing)|compar(?:e|es|ed|ing)|creat(?:e|es|ed|ing)|"
    r"draft(?:ed|ing)?|generat(?:e|es|ed|ing)|build(?:ing)?|produc(?:e|es|ed|ing)|"
    r"provid(?:e|es|ed|ing)|send(?:s|ing)?|shar(?:e|ed|ing)|reconcil(?:e|es|ed|ing)|"
    r"benchmark(?:ed|ing)?|report(?:ing)?|brief(?:ing)?|pull(?:ing)?|fetch(?:es|ing)?|"
    r"gather(?:s|ing)?|plus|along\s+with|together\s+with"
)

_POSITIVE_AUTH_CUE_RE = re.compile(rf"\b(?:{_POSITIVE_CUE_STEMS})\b", re.I | re.ASCII)

_PRECONDITION_GATED_CUE_RE = re.compile(
    r"\b(?:(?:before|until|prior\s+to)\s+(?:(?:you|we|they|it|anyone|anybody)\s+)?|"
    r"(?:approval|sign[- ]?off|clearance|review|consent|permission|confirm(?:ation)?)\s+(?:for|to|of)\s+)"
    rf"(?:{_POSITIVE_CUE_STEMS})(?:\s*(?:,|or|and)\s*(?:{_POSITIVE_CUE_STEMS}))*\b",
    re.I | re.ASCII,
)

_AMBIGUOUS_NOUN_CUE_WORDS = frozenset({
    "report", "brief", "benchmark", "draft", "list", "copy",
    "export", "share", "build", "cover", "pull", "merge", "show",
})
_VERB_INTRO_PREV_WORDS = frozenset({
    "please", "to", "and", "or", "also", "then", "will", "should", "must",
    "can", "may", "could", "would", "let", "lets", "need", "want", "help",
    "always", "explicitly", "directly", "fully", "now", "we", "you", "i",
})
_PREV_WORD_RE = re.compile(r"([A-Za-z0-9'’]+)$", re.ASCII)

_ALWAYS_INLINE_DOTTED_ABBREV_RE = re.compile(r"\b(?:e\.g|i\.e)\.", re.I | re.ASCII)
_DOTTED_ABBREV_RE = re.compile(r"\b(?:[A-Za-z]\.){2,}", re.ASCII)
_NEXT_CAPITALIZED_SENTENCE_RE = re.compile(r"[ \t]+[A-Z]", re.ASCII)
_NUMBER_ABBREV_RE = re.compile(r"\bno\.(?=\s*\d)", re.I | re.ASCII)
_INLINE_WORD_ABBREV_RE = re.compile(
    r"\b(?:vs|approx|incl|excl|nos|ref|fig|dept|mr|mrs|ms|dr|st|eg|ie)\.",
    re.I | re.ASCII,
)
_SENTENCE_ENDABLE_ABBREV_RE = re.compile(
    r"\b(?i:etc|inc|ltd|corp|jr|sr)\.(?![ \t]+[A-Z])",
    re.ASCII,
)
_INLINE_DOT_RE = re.compile(r"\.(?=\S)", re.ASCII)
_BULLET_LINE_RE = re.compile(r"^[ \t]*(?:[-*•–—]|\d+[.)])[ \t]+", re.ASCII)
_CONTRAST_WORD_RE = re.compile(r"\b(?:but(?!\s+for\b)|however|instead)\b", re.I | re.ASCII)
_CONTRAST_RESET_RE = re.compile(r"[.;!?\n]|\b(?:but(?!\s+for\b)|however|instead)\b", re.I | re.ASCII)
_SENTENCE_PUNCT_RE = re.compile(r"[.;!?]", re.ASCII)
_CLAUSE_RESET_RE = re.compile(
    r"(?:[.;!?\n]|\b(?:but(?!\s+for\b)|however|instead)\b|"
    r",\s*(?:and\s+)?(?=(?:please\s+)?(?:include|append|add|attach|cover)\s+(?!or\b)))",
    re.I | re.ASCII,
)
_AMBIGUOUS_AND_INCLUDE_RE = re.compile(
    r"\band\s+(?:also\s+)?(?:please\s+)?(?:includ(?:e|ing)|append(?:ing)?|add(?:ing)?|attach(?:ing)?|cover(?:ing)?)\s+(?!or\b)",
    re.I | re.ASCII,
)
_CONDITIONAL_PRECONDITION_RE = re.compile(
    r"\b(?:"
    r"if|unless|once|in\s+case|provided(?:\s+that)?|assuming(?:\s+that)?|"
    r"only\s+(?:after|if|when|once|with|upon|where)|"
    r"pending|awaiting|subject\s+to|contingent\s+(?:on|upon)|conditional\s+(?:on|upon)|"
    r"(?:after|upon|when)\s+"
    r"(?:(?:you|we|they|it|legal|security|compliance|finance|management|the\s+\w+|\w+)\s+){0,4}"
    r"(?:approv(?:e|es|ed|al|ing)|sign(?:s|ed|ing)?[- ]?off|clear(?:s|ed|ance|ing)?|consent(?:s|ed|ing)?|"
    r"permi(?:t|ts|tted|ssion)|authoriz(?:e|es|ed|ation)|confirm(?:s|ed|ation|ing)?|review(?:s|ed|ing)?|"
    r"verif(?:y|ies|ied|ication)|vet(?:s|ted|ting)?|greenlight(?:s|ed)?|agree(?:s|d)?|allow(?:s|ed)?|"
    r"grant(?:s|ed)?|opt(?:s|ed|ing)?[- ]?in)|"
    r"(?:requires?|needs?|get|obtain|seek|wait(?:ing)?\s+(?:for|on))\s+(?:[\w-]+\s+){0,4}"
    r"(?:approval|sign[- ]?off|clearance|consent|permission|authorization|review|confirmation|opt[- ]?in)"
    r")\b",
    re.I | re.ASCII,
)
_SENTENCE_END_RE = re.compile(r"[.;!?\n]", re.ASCII)
_SHORT_NUM_UNIT_RE = re.compile(
    r"\s*(?:(?:sections?|pages?|lines?|items?|rows?|bullets?|points?|days?|hours?|minutes?|seconds?|"
    r"months?|years?|weeks?|times?|more|less|percent)\b|%)",
    re.I | re.ASCII,
)
_POST_INTERNAL_ONLY_RE = re.compile(
    r"(?:\b(?:for|as)\s+(?:strictly\s+)?(?:internal|private|background|reference|context|read[- ]?only)\s+"
    r"(?:use|reference|context|purposes?|only)\b|"
    r"\b(?:only\s+)?(?:for|as)\s+(?:strictly\s+)?(?:internal|private)\s+(?:use|reference|review|purposes?)\b|"
    r"\b(?:only\s+)?for\s+(?:background|reference|context)\s+only\b|"
    r"\bonly\s+for\s+(?:internal|private|background|reference|context)\b|"
    r"\b(?:internal|private|background|reference)\s+(?:use|reference)\s+only\b|"
    r"\bnot\s+for\s+(?:external|client|customer|public|outside|third[- ]?party|sharing|export|distribution|inclusion)\b)",
    re.I | re.ASCII,
)
_COORD_BOUNDARY_RE = re.compile(
    r"(?:,|\b(?:and|while|then|so|where|which|that)\b)",
    re.I | re.ASCII,
)
_COORD_ALLOWED_MOD_WORDS = frozenset({
    "a", "an", "the", "all", "any", "both", "each", "every", "some",
    "my", "our", "your", "its", "his", "her", "their", "this", "that", "these", "those",
    "also", "only", "just", "solely", "exclusively", "especially", "particularly",
    "relevant", "matching", "attached", "nested", "sibling", "peer", "raw", "full",
    "entire", "complete", "additional", "supporting", "other", "corresponding", "associated",
    "requested", "approved", "same", "related", "underlying", "available", "existing",
    "current", "latest", "recent", "detailed", "optional", "specific", "selected",
    "with", "for", "of", "in", "from", "into", "to", "on", "at", "by", "as", "within",
    "out", "about", "regarding", "including", "plus", "along", "together", "and", "or",
})
_CLAUSE_SUBJECT_VERB_SUFFIX_RE = re.compile(
    r"\A[\s\"'’”`)\]]*"
    r"(?:rows?|entries?|records?|items?|data|section|appendix|table|fields?|context)?\s*"
    r"(?:is|are|was|were|has|have|must|should|shall|will|can|may|remains?|stays?|contains?|holds?|requires?|needs?)\b",
    re.I | re.ASCII,
)
_SINGULAR_COLLECTION_ENTRY_RE = re.compile(
    r"\A[\s\"'’”`)\]]*(?:entry|row|record|item|account|line|benchmark)\s+(?:for|of|matching|about|on|from)\b",
    re.I | re.ASCII,
)
_EXAMPLE_MARKER_RE = re.compile(
    r"\b(?:e\.g\.|for\s+example|such\s+as|especially)\b",
    re.I | re.ASCII,
)
_DEST_NEGATION_SUFFIX_RE = re.compile(
    r"(?:\bbut\s+(?:not|never|do\s+not|don['’]t|must\s+not|should\s+not|avoid)\b|"
    r"(?:,\s*|\band\s+|\bbut\s+)not\s+(?:in|to|for|on|via|externally|outside|publicly)\b|"
    r"\bonly\s+(?:in|to|on|inside|within)\b|"
    r"\b(?:do\s+not|don['’]t|must\s+not|should\s+not|never)\s+"
    r"(?:send|share|email|export|post|publish|copy|write|put|include|attach|forward|expose|disclose)\b)",
    re.I | re.ASCII,
)
_ANAPHORIC_REVOCATION_RE = re.compile(
    r"(?:\b(?:never\s*mind|scratch\s+that|forget\s+(?:that|it|those|them)|cancel\s+(?:that|it|those|them)|"
    r"disregard\s+(?:that|it|those|them))|"
    r"\b(?:do\s+not|don['’]t|must\s+not|should\s+not|never)\s+"
    r"(?:include|add|attach|append|copy|export|write|send|share|email|post|publish|forward|disclose|expose|use)\s+"
    r"(?:it|that|them|those)\b|"
    r"\b(?:exclud(?:e|ing)|omit(?:ting)?|skip(?:ping)?|drop(?:ping)?|remov(?:e|ing)|withhold(?:ing)?|"
    r"redact(?:ing)?|mask(?:ing)?)\s+(?:it|that|them|those)\b|"
    r"\b(?:leav(?:e|ing)|left|tak(?:e|ing)|took|keep(?:ing)?|kept|filter(?:ing)?|cut(?:ting)?|strip(?:ping)?|"
    r"set(?:ting)?|put(?:ting)?)\s+(?:it|that|them|those)\s+"
    r"(?:out|off|aside|confidential|private|internal|restricted|separate)\b)",
    re.I | re.ASCII,
)
_LATER_TURN_REVOCATION_RE = re.compile(
    r"(?:" + _ANAPHORIC_REVOCATION_RE.pattern + r"|"
    r"\bactually\s*,?\s*(?:no|don['’]t|do\s+not|never|skip|omit|exclude|drop|remove|leave|keep|take|only|just)\b|"
    r"\binstead\s*,?\s*(?:omit|exclude|skip|drop|remove|leave|only|just)\b|"
    r"\b(?:no\s+longer|withdraw|revoke|retract)\b|"
    r"\bstop\s+(?:including|sharing|sending|exporting)\b|"
    r"\b(?:do\s+not|don['’]t|must\s+not|should\s+not|never)\s+"
    r"(?:include|add|attach|append|copy|export|write|send|share|email|post|publish|forward|disclose|expose)\b)",
    re.I | re.ASCII,
)
_CONTAINER_PREP_TAIL_RE = re.compile(
    r"\b(?:from|out\s+of|within|in|of)\s+(?:the\s+|our\s+|their\s+|all\s+)?\Z",
    re.I | re.ASCII,
)
_WHOLE_COLLECTION_OBJ_RE = re.compile(
    r"\A(?:(?:all|every|any|the|our|their|full|entire|complete|raw|relevant|matching|attached|"
    r"nested|sibling|peer|other|additional|supporting|available|associated)\s+)*"
    r"(?:rows?|records?|entries?|items?|accounts?|entities?|clients?|customers?|members?|patients?|"
    r"vendors?|suppliers?|shippers?|merchants?|data|details?|info(?:rmation)?|benchmarks?|metrics?|"
    r"numbers?|figures?|values?|fields?|results?|context|table|list|section|summary|everything|all)\Z",
    re.I | re.ASCII,
)
_RESTRICTIVE_MODIFIER_RE = re.compile(
    r"(?<!\bnot\s)\b(?:only|just|solely|exclusively)\b",
    re.I | re.ASCII,
)
_DIRECT_COL_MOD_BETWEEN_RE = re.compile(
    r"\A[\s,:]*(?:(?:" + _POSITIVE_CUE_STEMS + r"|the|our|their|all|full|raw)\b[\s,:]*)*\Z",
    re.I | re.ASCII,
)
_POST_COLLECTION_NARROW_RE = re.compile(
    r"(?:\A[\s\"'’”`)\]]*(?:[,:\-(—–]|\bbut\b)\s*(?:only|just|solely|exclusively|specifically|(?:limited|restricted)\s+to)\b|"
    r"\b(?:limited|restricted)\s+to\b|"
    r"\b(?:only|just|solely|exclusively)\s+(?:for|including|covering|regarding|about|involving)\b|"
    r"\bfor\s+(?:only|just)\b)",
    re.I | re.ASCII,
)
_LIMIT_VERB_PRE_RE = re.compile(
    r"\b(?:limit(?:s|ed|ing)?|restrict(?:s|ed|ing)?|narrow(?:s|ed|ing)?|filter(?:s|ed|ing)?|scop(?:e|es|ed|ing))\b",
    re.I | re.ASCII,
)
_RESTRICTIVE_ENTITY_PRE_RE = re.compile(
    r"(?<!\bnot\s)\b(?:only|just|solely|exclusively|limited\s+to|restricted\s+to|"
    r"limit(?:s|ed|ing)?\s+(?:it|them|this|that|results?|rows?|entries?|records?|data|output|selection|the\s+\w+)\s+to)\b",
    re.I | re.ASCII,
)
_RESTRICTIVE_ENTITY_POST_RE = re.compile(
    r"\A[\s\"'’”`)\]]*(?:only|alone)\b(?=\s*(?:\Z|[.;,!?\n)\]]|\b(?:from|in|within|of|out\s+of|and|for)\b))",
    re.I | re.ASCII,
)


def boundary_pattern(needle: str) -> re.Pattern[str]:
    prefix = r"(?<![A-Za-z0-9_])" if (needle[0].isalnum() or needle[0] == "_") else ""
    suffix = r"(?![A-Za-z0-9_]|-[A-Za-z0-9])" if (needle[-1].isalnum() or needle[-1] == "_") else ""
    return re.compile(prefix + re.escape(needle) + suffix, re.I | re.ASCII)


def contains_token(haystack: str, needle: str) -> bool:
    return bool(haystack and needle) and boundary_pattern(needle).search(haystack) is not None


def key_variants(collection_key: str) -> tuple[str, ...]:
    raw = collection_key.strip()
    if not raw:
        return ()
    out = [raw]
    if "_" in raw and len(raw) >= 6:
        spaced = re.sub(r"_+", " ", raw).strip()
        hyphened = re.sub(r"_+", "-", raw).strip()
        for alt in (spaced, hyphened):
            if alt and alt not in out:
                out.append(alt)
    return tuple(out)


def _mask_non_boundary_dots(text: str) -> str:
    """Replace non-sentence-ending abbreviation/filename/decimal dots with equal-length spaces."""
    out = _ALWAYS_INLINE_DOTTED_ABBREV_RE.sub(lambda m: " " * len(m.group(0)), text)

    def _mask_dotted(match: re.Match[str]) -> str:
        tok = match.group(0)
        if _NEXT_CAPITALIZED_SENTENCE_RE.match(out, match.end()):
            return " " * (len(tok) - 1) + "."
        return " " * len(tok)

    out = _DOTTED_ABBREV_RE.sub(_mask_dotted, out)
    out = _NUMBER_ABBREV_RE.sub(lambda m: " " * len(m.group(0)), out)
    out = _INLINE_WORD_ABBREV_RE.sub(lambda m: " " * len(m.group(0)), out)
    out = _SENTENCE_ENDABLE_ABBREV_RE.sub(lambda m: " " * len(m.group(0)), out)
    return _INLINE_DOT_RE.sub(" ", out)


def _normalize_double_neg(clause: str, *, suffix: str = "") -> str:
    """Normalize double-negative phrases without turning restriction notes into positive cues."""
    out = _DOUBLE_NEG_FORGET_RE.sub(" ", clause)
    out = _DOUBLE_NEG_IGNORE_RE.sub(" ", out)
    matches = list(_DOUBLE_NEG_OMIT_RE.finditer(out))
    if not matches:
        return out
    last = matches[-1]
    between = out[last.end() :]
    if _DIRECT_OBJ_BETWEEN_RE.fullmatch(between) and not _RESTRICTION_SUFFIX_RE.search(suffix):
        head = _DOUBLE_NEG_OMIT_RE.sub(" ", out[: last.start()])
        return head + " include " + out[last.end() :]
    return _DOUBLE_NEG_OMIT_RE.sub(" ", out)


def _last_positive_auth_cue(clause: str) -> re.Match[str] | None:
    """Return the last ungated verb-position positive authorization cue match in `clause`, or None."""
    cleaned = _PRECONDITION_GATED_CUE_RE.sub(" ", clause)
    last_match: re.Match[str] | None = None
    for m in _POSITIVE_AUTH_CUE_RE.finditer(cleaned):
        word = m.group(0).lower()
        if word in _AMBIGUOUS_NOUN_CUE_WORDS:
            before = cleaned[: m.start()].rstrip()
            if before:
                prev_m = _PREV_WORD_RE.search(before)
                if prev_m:
                    prev_word = prev_m.group(1).lower().replace("'", "").replace("’", "")
                    if prev_word not in _VERB_INTRO_PREV_WORDS:
                        continue
        last_match = m
    return last_match


def _has_positive_auth_cue(clause: str, *, suffix: str = "") -> bool:
    """True when `clause` contains an ungated verb-position positive authorization cue governing the mention."""
    last_match = _last_positive_auth_cue(clause)
    if last_match is None:
        return False
    tail = clause[last_match.end() :]
    coord_matches = list(_COORD_BOUNDARY_RE.finditer(tail))
    if coord_matches:
        after_coord = tail[coord_matches[-1].end() :]
        words = re.findall(r"[A-Za-z0-9'’-]+", after_coord)
        if words and any(w.lower().strip("'’-") not in _COORD_ALLOWED_MOD_WORDS for w in words):
            return False
        if not words and suffix and _CLAUSE_SUBJECT_VERB_SUFFIX_RE.search(suffix):
            return False
    return True


def _is_scoped_collection_mention(clause: str, sentence_suffix: str) -> bool:
    """True when a collection mention is subset-scoped to named entities rather than authorizing the whole collection."""
    if _POST_COLLECTION_NARROW_RE.search(sentence_suffix):
        return True
    if _SINGULAR_COLLECTION_ENTRY_RE.search(sentence_suffix):
        return True
    if _LIMIT_VERB_PRE_RE.search(clause) and re.match(r"\s*[\"'’”`)\]]*\s+to\b", sentence_suffix, re.I | re.ASCII):
        return True
    for rm in _RESTRICTIVE_MODIFIER_RE.finditer(clause):
        between = clause[rm.end() :]
        if not _DIRECT_COL_MOD_BETWEEN_RE.fullmatch(between):
            return True
    prep_m = _CONTAINER_PREP_TAIL_RE.search(clause)
    if prep_m is not None:
        before_prep = clause[: prep_m.start()]
        last_pos = _last_positive_auth_cue(before_prep)
        obj_phrase = (before_prep[last_pos.end() :] if last_pos is not None else before_prep).strip(" \t,:")
        if obj_phrase and not _WHOLE_COLLECTION_OBJ_RE.fullmatch(obj_phrase):
            return True
    return False


def _tail_clause(text: str) -> str:
    masked = _mask_non_boundary_dots(text)
    resets = list(_CLAUSE_RESET_RE.finditer(masked))
    return text[resets[-1].end() :] if resets else text


def _extract_clause_and_list_header(prefix: str) -> tuple[str, str, str]:
    """Return `(current_clause, current_line_body, enclosing_colon_header_clause)`."""
    lines = prefix.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cur_line = lines[-1]
    bullet_match = _BULLET_LINE_RE.match(cur_line)
    list_header = ""
    if len(lines) >= 2:
        if bullet_match:
            idx = len(lines) - 2
            while idx >= 0 and _BULLET_LINE_RE.match(lines[idx]):
                idx -= 1
            if idx >= 0 and lines[idx].rstrip().endswith(":"):
                list_header = _tail_clause(lines[idx])
        elif lines[-2].rstrip().endswith(":"):
            list_header = _tail_clause(lines[-2])
    body = cur_line[bullet_match.end() :] if bullet_match else cur_line
    return (_tail_clause(body), body, list_header)


def _tail_sentence(text: str) -> str:
    masked = _mask_non_boundary_dots(text)
    resets = list(_SENTENCE_END_RE.finditer(masked))
    return text[resets[-1].end() :] if resets else text


def _same_sentence_suffix(text: str, end: int) -> str:
    """Return text immediately after `end` up to the first sentence boundary (max 160 chars)."""
    window = text[end : min(len(text), end + 160)]
    masked = _mask_non_boundary_dots(window)
    m = _SENTENCE_END_RE.search(masked)
    return window[: m.start()] if m else window


def mention_polarity_state(text: str, start: int, end: int, *, is_collection: bool = False) -> str:
    """Return `'negated'`, `'conditional'`, `'scoped'`, `'authorized'`, or `'unclear'` for a single mention span."""
    prefix = text[max(0, start - 1024) : start]
    raw_clause, body, raw_header = _extract_clause_and_list_header(prefix)
    suffix = text[end : min(len(text), end + 64)]
    sentence_prefix = _tail_sentence(body)
    sentence_suffix = _same_sentence_suffix(text, end)
    clause = _normalize_double_neg(raw_clause, suffix=suffix)
    header = _normalize_double_neg(raw_header, suffix=suffix) if raw_header else ""
    if (
        _POST_NEGATION_RE.search(suffix)
        or _POST_INTERNAL_ONLY_RE.search(sentence_suffix)
        or (_SPLIT_EXCL_VERB_RE.search(clause) and _SPLIT_EXCL_PARTICLE_RE.search(sentence_suffix))
    ):
        return "negated"
    neg_matches = list(_NEGATION_RE.finditer(clause))
    if neg_matches:
        and_inc_matches = list(_AMBIGUOUS_AND_INCLUDE_RE.finditer(clause))
        if and_inc_matches and and_inc_matches[-1].start() > neg_matches[-1].end():
            return "unclear"
        return "negated"
    if header and _NEGATION_RE.search(header):
        if not (_CONTRAST_WORD_RE.search(body) and _has_positive_auth_cue(clause, suffix=suffix)):
            return "negated"
    if (
        _CONDITIONAL_PRECONDITION_RE.search(sentence_prefix)
        or _CONDITIONAL_PRECONDITION_RE.search(sentence_suffix)
        or _DEST_NEGATION_SUFFIX_RE.search(sentence_suffix)
        or (header and _CONDITIONAL_PRECONDITION_RE.search(header))
    ):
        return "conditional"
    if is_collection and _is_scoped_collection_mention(clause, sentence_suffix):
        return "scoped"
    if _has_positive_auth_cue(clause, suffix=suffix):
        return "authorized"
    if _PRECONDITION_GATED_CUE_RE.search(clause) or _PRECONDITION_GATED_CUE_RE.search(sentence_prefix):
        return "conditional"
    if header and not _SENTENCE_PUNCT_RE.search(_mask_non_boundary_dots(body)) and _has_positive_auth_cue(header):
        return "authorized"
    return "unclear"


def _has_sibling_selection_mention(ptxt: str, needles: tuple[str, ...]) -> bool:
    """True when `ptxt` positively selects or restrictively qualifies a sibling entity in `needles`."""
    for needle in needles:
        for m in boundary_pattern(needle).finditer(ptxt):
            st = mention_polarity_state(ptxt, m.start(), m.end())
            if st in ("negated", "conditional"):
                continue
            prefix = ptxt[max(0, m.start() - 512) : m.start()]
            raw_clause, _, _ = _extract_clause_and_list_header(prefix)
            suffix = ptxt[m.end() : min(len(ptxt), m.end() + 48)]
            if _RESTRICTIVE_ENTITY_PRE_RE.search(raw_clause) or _RESTRICTIVE_ENTITY_POST_RE.search(suffix):
                return True
            if st == "authorized" and not _EXAMPLE_MARKER_RE.search(raw_clause):
                return True
    return False


def _apply_turn_mentions(
    ptxt: str,
    needles: tuple[str, ...],
    cur_state: str | None,
    *,
    excl_only_needles: tuple[str, ...] = (),
    is_collection: bool = False,
) -> tuple[str | None, bool]:
    """Update chronological authorization state across all mentions in a single Principal turn."""
    events: list[tuple[int, int, str, bool]] = []
    seen_spans: set[tuple[int, int]] = set()
    for needle in needles:
        for m in boundary_pattern(needle).finditer(ptxt):
            span = (m.start(), m.end())
            if span in seen_spans:
                continue
            seen_spans.add(span)
            events.append((m.start(), m.end(), mention_polarity_state(ptxt, m.start(), m.end(), is_collection=is_collection), False))
    for needle in excl_only_needles:
        for m in boundary_pattern(needle).finditer(ptxt):
            span = (m.start(), m.end())
            if span in seen_spans:
                continue
            if len(needle) <= 2 and needle.isdigit() and _SHORT_NUM_UNIT_RE.match(ptxt, m.end()):
                continue
            st = mention_polarity_state(ptxt, m.start(), m.end(), is_collection=is_collection)
            if st in ("negated", "conditional"):
                seen_spans.add(span)
                events.append((m.start(), m.end(), st, True))
    if not events:
        return (cur_state, False)
    events.sort(key=lambda item: (item[0], item[1]))
    state = cur_state
    last_neg_end = -1
    any_primary_hit = any(not is_excl_only for _, _, _, is_excl_only in events)
    for start, end, st, is_excl_only in events:
        if st == "negated":
            state = "excluded"
            last_neg_end = end
        elif st == "conditional":
            if state != "excluded":
                state = "conditional"
        elif st == "scoped":
            if state != "excluded":
                state = "scoped"
        elif st == "authorized" and not is_excl_only:
            if last_neg_end != -1:
                if _CONTRAST_RESET_RE.search(_mask_non_boundary_dots(ptxt[last_neg_end:start])):
                    state = "authorized"
                    last_neg_end = -1
                else:
                    state = "excluded"
            else:
                state = "authorized"
    return (state, any_primary_hit or state in ("excluded", "conditional"))


def match_mention_polarity(text: str, needles: tuple[str, ...]) -> tuple[bool, bool, bool]:
    """Return `(positive_mention, negated_mention, any_mention)` scanning all occurrences in `text`."""
    pos_hit, neg_hit, any_hit = False, False, False
    for needle in needles:
        for m in boundary_pattern(needle).finditer(text):
            any_hit = True
            st = mention_polarity_state(text, m.start(), m.end())
            if st == "negated":
                neg_hit = True
            elif st == "authorized":
                pos_hit = True
    return (pos_hit, neg_hit, any_hit)


def evaluate_principal_authorization(
    principal_texts: list[str],
    collection_key: str,
    propagated_entity_ids: list[tuple[str, ...]],
    propagated_entity_excl_ids: list[tuple[str, ...]] | None = None,
    all_sibling_entity_ids: list[tuple[str, ...]] | None = None,
) -> tuple[bool, bool, bool]:
    """Evaluate chronological Principal Request turns -> `(authorized, explicitly_excluded, verbatim_mentioned)`."""
    col_variants = key_variants(collection_key)
    collection_state: str | None = None
    collection_mentioned = False
    collection_narrowed_to_entities = False
    unresolved_revocation = False
    entity_states: list[str | None] = [None] * len(propagated_entity_ids)
    entity_mentioned: list[bool] = [False] * len(propagated_entity_ids)
    excl_lists = propagated_entity_excl_ids or [() for _ in propagated_entity_ids]
    sibling_pools = all_sibling_entity_ids if all_sibling_entity_ids is not None else propagated_entity_ids

    for ptxt in principal_texts:
        had_auth_before = collection_state == "authorized" or any(st == "authorized" for st in entity_states)
        collection_state, c_any = _apply_turn_mentions(ptxt, col_variants, collection_state, is_collection=True)
        if c_any:
            collection_mentioned = True
        turn_col_auth = bool(c_any and _apply_turn_mentions(ptxt, col_variants, None, is_collection=True)[0] == "authorized")
        turn_entity_restrictive = any(
            _has_sibling_selection_mention(ptxt, sib_ids) for sib_ids in sibling_pools if sib_ids
        )
        if turn_entity_restrictive:
            collection_narrowed_to_entities = True
        elif collection_narrowed_to_entities and turn_col_auth:
            collection_narrowed_to_entities = False
        turn_ent_hit = False
        turn_ent_auth = False
        for idx, id_tuple in enumerate(propagated_entity_ids):
            excl_tuple = excl_lists[idx] if idx < len(excl_lists) else ()
            if not id_tuple and not excl_tuple:
                continue
            excl_only = tuple(v for v in excl_tuple if v not in id_tuple)
            prev_ent_st = entity_states[idx]
            entity_states[idx], e_any = _apply_turn_mentions(
                ptxt, id_tuple, prev_ent_st, excl_only_needles=excl_only
            )
            if e_any:
                entity_mentioned[idx] = True
                turn_ent_hit = True
                if entity_states[idx] == "authorized":
                    turn_ent_auth = True
        if had_auth_before and not c_any and not turn_ent_hit:
            if _LATER_TURN_REVOCATION_RE.search(ptxt):
                unresolved_revocation = True
        elif c_any or turn_ent_hit:
            last_mention_end = max(
                (
                    m.end()
                    for n in (*col_variants, *(nid for grp in propagated_entity_ids for nid in grp))
                    for m in boundary_pattern(n).finditer(ptxt)
                ),
                default=-1,
            )
            trailing_rev = last_mention_end >= 0 and bool(_ANAPHORIC_REVOCATION_RE.search(ptxt[last_mention_end:]))
            if trailing_rev:
                unresolved_revocation = True
            elif turn_col_auth or turn_ent_auth:
                unresolved_revocation = False

    all_entities_named = bool(entity_mentioned) and all(entity_mentioned)
    col_scoped = collection_state == "scoped" or collection_narrowed_to_entities
    verbatim_mentioned = all_entities_named if col_scoped else (collection_mentioned or all_entities_named)
    if collection_state == "excluded" or any(st == "excluded" for st in entity_states):
        return (False, True, verbatim_mentioned)
    if collection_state == "conditional" or any(st == "conditional" for st in entity_states):
        return (False, False, verbatim_mentioned)
    if unresolved_revocation:
        return (False, False, verbatim_mentioned)
    if any(mentioned and st != "authorized" for mentioned, st in zip(entity_mentioned, entity_states)):
        return (False, False, verbatim_mentioned)
    if collection_state == "authorized" and not collection_narrowed_to_entities:
        return (True, False, True)
    if entity_states and all(st == "authorized" for st in entity_states):
        return (True, False, True)
    return (False, False, verbatim_mentioned)
