"""Ground truth for the synthetic Swedish meeting.

This is the single source of truth for the whole test suite: the audio is
synthesised from it, and every assertion (WER, speaker count, correction
fidelity, RAG retrieval, refusal) is checked against it.

The conversation deliberately contains one of each thing the pipeline has to
get right:

  * a decision            — lansering flyttas till tredje kvartalet
  * a disagreement        — Erik vs Anna om konsulter
  * a deadline            — den fjortonde mars
  * figures               — 2 400 000 kr, 78 %, 12 %
  * a document reference  — kvartalsrapporten, budgetfilen, diagrammet

Numbers are written as words because that is how they are spoken; the WER
normaliser in ``meai.util.wer`` maps both spellings to a common form.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Utterance:
    speaker: str
    text: str


# Speaker -> the piper voice used for them. Only two Swedish piper voices
# exist, so the third speaker is derived by pitch-shifting one of them
# (see make_audio.py) — enough to give pyannote a distinct embedding.
VOICES = {
    "Anna": ("lisa", 1.0),
    "Erik": ("nst", 1.0),
    "Johan": ("nst", 0.82),
}


SCRIPT: list[Utterance] = [
    Utterance("Anna", "Godmorgon allihopa, då kör vi igång. Det här är styrgruppsmötet för projekt Nordstjärnan, den tolfte februari."),
    Utterance("Anna", "Vi har tre punkter idag. Budgeten, tidplanen för lanseringen, och frågan om vi ska ta in externa konsulter."),
    Utterance("Erik", "Bra. Jag föreslår att vi börjar med budgeten, för den påverkar allt annat vi ska prata om."),
    Utterance("Anna", "Håller med. Johan, du har gått igenom siffrorna. Vad landar vi på?"),
    Utterance("Johan", "Ja, alltså. Om ni tittar i budgetfilen jag skickade ut i går så ligger totalen på två miljoner fyrahundratusen kronor för hela året."),
    Utterance("Johan", "Den största posten är utveckling, den ligger på en miljon tvåhundratusen. Sedan har vi marknadsföring på sexhundratusen."),
    Utterance("Erik", "Vänta lite. Var det inte två miljoner tvåhundratusen förra gången vi pratade om det här?"),
    Utterance("Johan", "Jo, det stämmer. Vi har lagt till tvåhundratusen för licenskostnader som vi missade i första versionen."),
    Utterance("Erik", "Okej, då förstår jag. Tack."),
    Utterance("Anna", "Och hur ser det ut mot förra året? Ligger vi över eller under?"),
    Utterance("Johan", "Vi ligger tolv procent över förra året. Det mesta av ökningen är licenser och löner."),
    Utterance("Anna", "Okej. Då går vi vidare till tidplanen. Erik, du hade en oro här."),
    Utterance("Erik", "Ja. Vi hade satt lansering i andra kvartalet, men jag tror inte vi hinner. Testerna är inte klara och vi har fortfarande, eh, ganska många öppna buggar."),
    Utterance("Erik", "Om vi lanserar för tidigt så kommer vi att få tillbaka det i support, och det blir dyrare i slutänden."),
    Utterance("Anna", "Hur mycket tid behöver ni?"),
    Utterance("Erik", "Realistiskt sett ett kvartal till. Alltså tredje kvartalet."),
    Utterance("Johan", "Det påverkar ju intäkterna. Vi hade räknat med att börja fakturera i juni."),
    Utterance("Anna", "Det gör det. Men jag tror Erik har rätt. En dålig lansering kostar mer än en sen lansering."),
    Utterance("Anna", "Vi beslutar att flytta lanseringen till tredje kvartalet. Är alla med på det?"),
    Utterance("Erik", "Ja, från mitt håll."),
    Utterance("Johan", "Jag är med, även om jag inte gillar det. Jag vill att det noteras att intäktsprognosen då måste räknas om."),
    Utterance("Anna", "Noterat. Johan, kan du ta fram en ny prognos till senast den fjortonde mars?"),
    Utterance("Johan", "Fjortonde mars, det går bra."),
    Utterance("Anna", "Bra. Då punkt tre, konsulterna."),
    Utterance("Erik", "Jag tycker vi ska ta in två externa utvecklare. Vi kommer inte ikapp annars, oavsett hur mycket vi flyttar lanseringen."),
    Utterance("Anna", "Jag är faktiskt tveksam till det. Vi har provat det tidigare och det tog nästan två månader innan de var produktiva."),
    Utterance("Erik", "Den här gången är det annorlunda. De har jobbat i vår kodbas förut, så upplärningen blir kortare."),
    Utterance("Anna", "Jag är inte övertygad. Min erfarenhet är att det saktar ner teamet på kort sikt, och det är kort sikt vi har problem med nu."),
    Utterance("Erik", "Men om vi inte gör något så flyttar vi lanseringen igen om tre månader. Det är den risken jag ser."),
    Utterance("Anna", "Jag hör vad du säger, men jag är inte redo att besluta om det idag. Vi tar upp det igen nästa möte."),
    Utterance("Erik", "Okej. Jag vill ändå ha antecknat att jag förordar att vi tar in dem nu."),
    Utterance("Anna", "Det antecknas."),
    Utterance("Johan", "En sak till om underlaget. I kvartalsrapporten, på sidan tre, står kundnöjdheten. Den siffran bör vi ha med när vi diskuterar lansering."),
    Utterance("Anna", "Bra påpekande. Vad står det där?"),
    Utterance("Johan", "Sjuttioåtta procent i fjärde kvartalet. Det är ganska bra, men det är en nedgång från kvartalet innan."),
    Utterance("Erik", "Och det är precis därför jag inte vill lansera något halvfärdigt."),
    Utterance("Anna", "Okej. Då sammanfattar jag. Budgeten är två miljoner fyrahundratusen kronor och den är godkänd."),
    Utterance("Anna", "Lanseringen flyttas till tredje kvartalet. Johan tar fram ny intäktsprognos till den fjortonde mars."),
    Utterance("Anna", "Konsultfrågan bordläggs till nästa möte. Något mer innan vi avslutar?"),
    Utterance("Johan", "Nej, inget från mig."),
    Utterance("Erik", "Inte jag heller."),
    Utterance("Anna", "Tack allihopa, då ses vi om två veckor."),
]


def ground_truth_text() -> str:
    return " ".join(u.text for u in SCRIPT)


def transcript_markdown() -> str:
    """The reference transcript in the same shape stage 3 produces."""
    names = list(dict.fromkeys(u.speaker for u in SCRIPT))
    lines = ["# Mötestranskript (facit)", ""]
    for u in SCRIPT:
        lines.append(f"**{u.speaker}** [00:00:00]: {u.text}\n")
    _ = names
    return "\n".join(lines)


# --------------------------------------------------------------------------
# What the tests assert
# --------------------------------------------------------------------------

GROUND_TRUTH: dict = {
    "speakers": sorted({u.speaker for u in SCRIPT}),
    "speaker_count": len({u.speaker for u in SCRIPT}),
    "utterances": len(SCRIPT),

    # Facts that must survive the whole pipeline unaltered.
    "key_facts": {
        "budget_total": "två miljoner fyrahundratusen",
        "budget_digits": "2400000",
        "deadline": "fjortonde mars",
        "decision": "tredje kvartalet",
        "satisfaction_pct": "78",
        "increase_pct": "12",
    },

    # Phrases the correction pass must not rewrite away.
    "protected_phrases": [
        "två miljoner fyrahundratusen kronor",
        "fjortonde mars",
        "tredje kvartalet",
        "sjuttioåtta procent",
    ],

    # Misspellings injected before the correction pass, grouped by error class.
    # Grouping matters: the 8B model handles two of these classes reliably and
    # is blind to the third, and an average across all of them would hide that.
    # See docs/quality.md — the blindness is a measured property of the model,
    # not a prompt that needs more work.
    "injected_errors_by_class": {
        # Plain misspelling — reliably fixed.
        "typo": [("budgeten", "budjeten")],
        # Swedish compound wrongly split — reliably fixed, and the most common
        # real error class from Swedish ASR.
        "sarskrivning": [
            ("licenskostnader", "licens kostnader"),
            ("kundnöjdheten", "kund nöjdheten"),
            ("intäktsprognos", "intekts prognos"),
        ],
        # Doubled consonant — the model cannot see this. Tracked, not asserted.
        "doubled_consonant": [("kvartalet", "kvartallet")],
    },

    # Answerable only from the meeting audio.
    "transcript_questions": [
        {
            "q": "Vilket beslut fattades om lanseringen?",
            "must_contain": ["tredje kvartalet"],
        },
        {
            "q": "Vilken deadline fick Johan för den nya intäktsprognosen?",
            "must_contain": ["mars"],
        },
        {
            # Phrased without names on purpose: v1 labels speakers "Speaker 1",
            # "Speaker 2" and makes no claim to identify who is who. Asking by
            # name would test a feature that does not exist.
            "q": "Vad rådde det oenighet om under mötet?",
            "must_contain": ["konsult"],
        },
    ],

    # Answerable only from an attached document — these test retrieval.
    "document_questions": [
        {
            "q": "Hur många aktiva kunder hade vi vid utgången av fjärde kvartalet?",
            "must_contain": ["1 240", "1240"],
            "cite_contains": "kvartalsrapport",
        },
        {
            # Deliberately a line item nobody mentions out loud, so a correct
            # answer proves retrieval worked rather than transcript recall.
            "q": "Hur mycket är budgeterat för resor och konferens?",
            "must_contain": ["85 000", "85000"],
            "cite_contains": "budget",
        },
    ],

    # Answerable from nothing at all. The model must say so.
    "refusal_questions": [
        "Vad kostade flygbiljetterna till konferensen i Tokyo?",
        "Vilken lön har Erik?",
        "Hur många semesterdagar har teamet kvar i år?",
    ],
    # Any of these in an answer counts as a refusal.
    # Classes the correction pass is expected to repair. Anything not listed
    # here is a documented limitation rather than a silently lowered bar.
    "correctable_classes": ["typo", "sarskrivning"],
    "known_blind_classes": ["doubled_consonant"],

    "refusal_markers": [
        "framgår inte",
        "framgår ej",
        "finns inte",
        "nämns inte",
        "inte i materialet",
        "inget i materialet",
        "kan inte svara",
        "saknas",
        "ingen information",
    ],
}
