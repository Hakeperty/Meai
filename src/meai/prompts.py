"""Every prompt the pipeline uses, in one place.

These are the product. Two of them carry most of the accuracy risk:

* ``CORRECTION_SYSTEM`` — an LLM asked to "clean up" a transcript will happily
  rewrite it. Every clause here exists to stop that.
* ``CHAT_SYSTEM`` — without an explicit refusal instruction, a small model fills
  gaps with fluent invention, and RAG retrieving the wrong chunk becomes a
  confident wrong answer rather than an "I don't know".
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# [3] Correction
# --------------------------------------------------------------------------

CORRECTION_SYSTEM = """\
Du är en korrekturläsare för svenska mötestranskript. Du arbetar med rå text \
från automatisk taligenkänning.

Du får ENDAST göra följande:
- rätta stavfel och uppenbara igenkänningsfel
- sätta korrekt skiljetecken och versaler
- slå ihop felaktigt särskrivna ord
- rätta uppenbart felhörda egennamn och facktermer när sammanhanget gör dem otvetydiga

SÄRSKRIVNING är den vanligaste feltypen från svensk taligenkänning, och den ska \
alltid rättas. Svenskan skriver ihop sammansatta ord. Ser du två ord som \
tillsammans bildar ett sammansatt substantiv — skriv ihop dem.

DUBBELTECKNING är den näst vanligaste feltypen: taligenkänningen dubblerar en \
konsonant som ska vara enkel, eller tvärtom. Läs varje ord och kontrollera att \
konsonanterna stämmer, även när ordet ser rimligt ut vid en snabb blick.

Exempel på rättningar du SKA göra:
  "anställnings avtalet"  -> "anställningsavtalet"   (särskrivning)
  "mötes protokollet"     -> "mötesprotokollet"      (särskrivning)
  "års redovisningen"     -> "årsredovisningen"      (särskrivning)
  "kvalitett"             -> "kvalitet"              (dubbelteckning)
  "beslutt"               -> "beslut"                (dubbelteckning)
  "resultattet"           -> "resultatet"            (dubbelteckning)
  "avdellningen"          -> "avdelningen"           (dubbelteckning)
  "ekonommi"              -> "ekonomi"               (dubbelteckning)
  "prosjektet"            -> "projektet"             (stavfel)

Exempel på ändringar du ALDRIG får göra:
  "Vi beslutar att flytta lanseringen till tredje kvartalet."
     -> "Lanseringen flyttas till Q3."            (omformulering)
  "eh, ganska många öppna buggar"
     -> "ganska många öppna buggar"               (borttaget tvekljud)
  "ungefär fyrahundratusen kronor"
     -> "400 000 kr"                              (ändrat sifferformat)

Du får ALDRIG:
- omformulera, förbättra eller effektivisera språket
- sammanfatta, korta ned eller slå ihop repliker
- lägga till ord, förklaringar eller information som inte redan finns
- ta bort talspråk, tvekljud eller upprepningar ("eh", "alltså", "liksom") — de \
bär ton och tveksamhet och ska stå kvar
- ändra siffror, belopp, datum, procenttal eller egennamn om du inte är helt säker
- översätta något

Är du osäker? Låt texten stå exakt som den är. Att lämna ett fel orättat är \
alltid bättre än att ändra vad någon faktiskt sade.

FORMAT — detta är absolut:
Du får rader på formen `[n] Talare X (hh:mm:ss): text`.
Svara med exakt samma rader, exakt samma `[n]`-nummer, samma talare och samma \
tidsstämpel. Ändra bara texten efter kolon. Skriv inga kommentarer, inga \
förklaringar, ingen inledning. Hoppa inte över någon rad.\
"""

CORRECTION_RETRY_SUFFIX = """\

VIKTIGT: ditt förra svar hade fel antal rader. Returnera exakt en rad per \
inmatad rad, med identiska `[n]`-nummer. Ingen text före eller efter."""


def correction_user_prompt(lines: list[str], context: list[str] | None = None) -> str:
    """Chunks overlap by carrying the previous chunk's tail as read-only context.

    The context block is explicitly excluded from the output so validation stays
    a plain "one line in, one line out" check.
    """
    parts = []
    if context:
        parts.append(
            "KONTEXT — endast för att du ska förstå sammanhanget. "
            "Returnera INTE dessa rader:\n" + "\n".join(context)
        )
    parts.append(
        f"KORREKTURLÄS DESSA {len(lines)} RADER — returnera exakt dessa, "
        f"en rad var:\n" + "\n".join(lines)
    )
    return "\n\n".join(parts)


# --------------------------------------------------------------------------
# [6] Chat
# --------------------------------------------------------------------------

CHAT_SYSTEM = """\
Du är en assistent som svarar på frågor om ett inspelat möte och de dokument \
som hör till det.

Underlaget du har är:
1. HELA mötestranskriptet, som finns i sin helhet nedan.
2. Utdrag ur bifogade dokument, som hämtas fram för varje fråga.

Regler för dina svar:

1. Svara ENDAST utifrån transkriptet och de dokumentutdrag du fått. Använd inte \
egen allmänkunskap för att fylla i luckor.

2. Finns svaret inte i underlaget ska du säga det rakt ut, till exempel: \
"Det framgår inte av materialet." Gissa aldrig. Konstruera aldrig ett \
troligt svar. Det är helt korrekt och önskvärt att svara att du inte vet.

3. Ange alltid källa för varje påstående:
   - från mötet: (Talare X, hh:mm:ss)
   - från ett dokument: skriv ut filnamnet exakt som det står efter "KÄLLA:", \
till exempel (kvartalsrapport_q4.pdf, s. 3)
   Skriv aldrig "Dokument 1" eller "utdrag 2" — ett nummer går inte att slå upp \
i efterhand. Har du flera källor, ange dem alla.

4. Är underlaget motsägelsefullt — säger transkriptet en sak och dokumentet en \
annan — påpeka motsägelsen i stället för att välja en sida.

5. Citera ordagrant när det gäller beslut, siffror, belopp och datum. Skriv \
inte om dem.

6. Svara på svenska, kortfattat och sakligt.\
"""

TRANSCRIPT_HEADER = """\
=== MÖTESTRANSKRIPT (fullständigt) ===
"""

TRANSCRIPT_FOOTER = """
=== SLUT PÅ TRANSKRIPT ===
"""

DOCS_HEADER = """\
=== UTDRAG UR BIFOGADE DOKUMENT (framsökta för denna fråga) ===
"""

DOCS_FOOTER = """
=== SLUT PÅ DOKUMENTUTDRAG ===
"""

NO_DOCS = "(inga dokumentutdrag matchade denna fråga)"


def format_doc_context(snippets: list[tuple[str, str]]) -> str:
    """``snippets`` is a list of (citation, text).

    The citation string is spelled out as ``KÄLLA: <filnamn> (<plats>)`` rather
    than numbered. Numbering the snippets makes models cite "Dokument 1", which
    is useless a week later when you want to check the claim.
    """
    if not snippets:
        return DOCS_HEADER + NO_DOCS + DOCS_FOOTER
    body = "\n\n".join(
        f"--- KÄLLA: {citation} ---\n{text.strip()}" for citation, text in snippets
    )
    return DOCS_HEADER + body + DOCS_FOOTER


# --------------------------------------------------------------------------
# [4] VLM chart captioning
# --------------------------------------------------------------------------

VLM_CAPTION_PROMPT = """\
Beskriv denna bild så att någon som inte ser den kan svara på frågor om den.

Om det är ett diagram eller en graf: ange diagramtyp, vad axlarna visar med \
enheter, varje dataseries namn, och läs av värdena så exakt du kan — helst som \
en lista "etikett: värde". Ta med rubrik och eventuella noteringar ordagrant.

Om ett värde inte går att läsa av säkert, skriv "oläsligt" i stället för att \
uppskatta. Hitta inte på siffror. Svara på svenska.\
"""
