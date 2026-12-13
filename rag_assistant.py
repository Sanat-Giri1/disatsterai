
import os
import re
import json
import time

from dotenv import load_dotenv
from google import genai
import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "disaster_knowledge"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

TOP_K = 8
DISTANCE_THRESHOLD = 0.65

MAX_RETRIES = 3

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from .env file.")

client = genai.Client(api_key=GEMINI_API_KEY)

print("Loading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("Connecting to ChromaDB...")
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

print(f"Loaded collection: {COLLECTION_NAME}")
print(f"Available PDF chunks: {collection.count()}")


# ============================================================
# 2. GEMINI HELPER WITH RETRIES
# ============================================================

def ask_gemini(prompt, temperature=0.2, json_mode=False):

    config = {
        "temperature": temperature
    }

    if json_mode:
        config["response_mime_type"] = "application/json"

    for attempt in range(MAX_RETRIES):

        try:

            response = client.models.generate_content(
                model=LLM_MODEL,
                contents=prompt,
                config=config
            )

            if not response.text:
                raise ValueError("Gemini returned an empty response.")

            return response.text.strip()

        except Exception as error:

            error_message = str(error).upper()

            retryable = any(term in error_message for term in [
                "503",
                "UNAVAILABLE",
                "429",
                "RESOURCE_EXHAUSTED",
                "500",
                "INTERNAL",
                "502",
                "504",
                "TIMEOUT"
            ])

            if not retryable or attempt == MAX_RETRIES - 1:
                raise

            wait_time = 2 ** (attempt + 1)

            print(
                f"\nGemini temporarily unavailable."
                f"\nRetrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)

    raise RuntimeError("Gemini request failed.")


# ============================================================
# 3. JSON EXTRACTION
# ============================================================

def extract_json(text):

    text = text.strip()

    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("No valid JSON object found.")

    return json.loads(text[start:end + 1])


# ============================================================
# 4. QUESTION EXPANSION
# ============================================================

def expand_question(question):

    prompt = f"""
You are helping a Nepal disaster information retrieval system.

Expand the following question with relevant technical terms,
synonyms, and related disaster terminology.

Do not answer the question.

Keep the expansion short and relevant.
Do not change the original meaning.

Question:
{question}

Return only the expanded search query.
"""

    try:

        expanded = ask_gemini(
            prompt,
            temperature=0.1
        )

        return question + " " + expanded

    except Exception as error:

        print("Question expansion skipped:", error)

        return question


# ============================================================
# 5. PDF RETRIEVAL
# ============================================================

def retrieve_documents(question):

    search_query = expand_question(question)

    print("\nExpanded search query:")
    print(search_query)

    query_embedding = embedding_model.encode(
        search_query
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved = []

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):

        if not document or distance is None:
            continue

        retrieved.append({
            "document": document,
            "metadata": metadata or {},
            "distance": float(distance)
        })

    retrieved.sort(
        key=lambda item: item["distance"]
    )

    print("\nBest retrieval distance:")

    if retrieved:
        print(round(retrieved[0]["distance"], 4))
    else:
        print("No documents retrieved.")

    relevant_documents = [
        item for item in retrieved
        if item["distance"] <= DISTANCE_THRESHOLD
    ]

    print("\nRetrieved documents:")

    if not relevant_documents:

        print("No relevant PDF documents found.")

    else:

        for index, item in enumerate(
            relevant_documents,
            start=1
        ):

            metadata = item["metadata"]

            source = (
                metadata.get("source")
                or metadata.get("file_name")
                or metadata.get("document")
                or "Unknown PDF"
            )

            page = (
                metadata.get("page")
                or metadata.get("page_number")
                or metadata.get("page_num")
                or "Unknown"
            )

            print(
                f"{index}. {source} | "
                f"Page: {page} | "
                f"Distance: {item['distance']:.4f}"
            )

    return relevant_documents


# ============================================================
# 6. BUILD PDF CONTEXT
# ============================================================

def build_document_context(documents):

    context_parts = []
    source_map = {}

    for index, item in enumerate(documents, start=1):

        source_id = f"S{index}"

        metadata = item["metadata"]

        source = (
            metadata.get("source")
            or metadata.get("file_name")
            or metadata.get("document")
            or "Unknown PDF"
        )

        page = (
            metadata.get("page")
            or metadata.get("page_number")
            or metadata.get("page_num")
            or "Unknown"
        )

        source_map[source_id] = {
            "source": source,
            "page": page
        }

        context_parts.append(
            f"""
SOURCE ID: {source_id}
DOCUMENT: {source}
PDF PAGE: {page}

CONTENT:
{item['document']}
"""
        )

    context = "\n\n".join(context_parts)

    return context, source_map


# ============================================================
# 7. PDF EVIDENCE CLASSIFICATION
# ============================================================

def classify_pdf_evidence(question, context):

    if not context.strip():
        return "NONE"

    prompt = f"""
You are a strict evidence evaluator for DisasterAssist Nepal.

Determine whether the supplied PDF evidence answers
the user's question.

USER QUESTION:
{question}

PDF EVIDENCE:
{context}

Choose exactly one classification:

FULL:
The PDF evidence directly answers ALL important parts.

PARTIAL:
The PDF evidence answers AT LEAST ONE important part,
but other important parts are missing.

NONE:
The PDF evidence does not directly answer any important part.

STRICT RULES:

1. Use ONLY the supplied PDF evidence.
2. Do not use general knowledge.
3. Related keywords alone do not count as evidence.
4. A definition does not automatically answer a question
   asking about causes, impacts, effects, or consequences.
5. Evaluate every part of a multi-part question separately.
6. FULL requires support for ALL important parts.
7. If some parts are supported and others are missing,
   choose PARTIAL.
8. Check that the hazard type is the same.
9. Evidence about a GLOF is not automatically evidence
   about all floods.
10. Evidence about one earthquake is not automatically
    evidence about all earthquakes.
11. Do not generalize one disaster subtype to every
    disaster of that type.
12. Do not choose PARTIAL when the documents are unrelated.
13. Do not assume missing information.
14. A question about general knowledge, such as the capital
    of a country, should not be classified as FULL merely
    because the country is mentioned in the PDFs.
15. Evaluate whether the evidence actually answers
    the requested information.

Return ONLY valid JSON:

{{
    "classification": "FULL",
    "reason": "Brief explanation"
}}
"""

    try:

        response = ask_gemini(
            prompt,
            temperature=0,
            json_mode=True
        )

        result = extract_json(response)

        classification = (
            result.get("classification", "NONE")
            .strip()
            .upper()
        )

        reason = result.get(
            "reason",
            "No reason provided."
        )

        if classification not in [
            "FULL",
            "PARTIAL",
            "NONE"
        ]:
            raise ValueError(
                f"Invalid classification: {classification}"
            )

        print("\nEvidence classification reason:")
        print(reason)

        return classification

    except Exception as error:

        print(
            "\nEvidence classification failed:",
            error
        )

        # IMPORTANT:
        # API failure is not the same as missing PDF evidence.
        return "UNKNOWN"


# ============================================================
# 8. CITATION VALIDATION
# ============================================================

def validate_citations(answer, source_map):

    citation_groups = re.findall(
        r"\[([^\]]+)\]",
        answer
    )

    citations = []

    for group in citation_groups:

        found = re.findall(
            r"\bS\d+\b",
            group
        )

        citations.extend(found)

    invalid_citations = [
        citation for citation in citations
        if citation not in source_map
    ]

    if invalid_citations:

        print("\nWarning: Invalid citations found:")
        print(invalid_citations)

        return False

    if not citations:

        print("\nWarning: No PDF citations found.")

        return False

    return True


# ============================================================
# 9. PDF ANSWER GENERATION
# ============================================================

def generate_pdf_answer(question, context):

    prompt = f"""
You are DisasterAssist Nepal, an AI assistant specializing
in disaster-related information about Nepal.

Answer the user's question using ONLY the supplied PDF evidence.

QUESTION:
{question}

PDF EVIDENCE:
{context}

INSTRUCTIONS:

1. Answer only what the PDFs explicitly support.
2. Do not add information from general knowledge.
3. Do not invent facts, statistics, dates, or locations.
4. Cite every important factual claim using source IDs.
5. Use citations like [S1], [S2].
6. Multiple sources can be cited as [S1, S2].
7. Do not use source IDs that are not provided.
8. Clearly state when the PDFs do not provide a detail.
9. Do not generalize GLOF-specific findings to all floods.
10. Keep the answer clear and well organized.
11. Avoid repeating the same statistics unnecessarily.
12. When sources report different figures for the same
    measurement, present the figures with their citations.
13. Explain differences only when the evidence supports it.
14. Do not silently choose one figure over another.
15. Distinguish houses, households, people, injuries,
    serious injuries, deaths, and missing persons.

Use this format:

DisasterAssist Nepal Answer:

[Direct answer]

Key findings:
- Finding 1 [S1]
- Finding 2 [S2]

Sources:
- [S1] Document name, PDF page number
- [S2] Document name, PDF page number

Only include sources actually used.
"""

    return ask_gemini(
        prompt,
        temperature=0.2
    )


# ============================================================
# 10. PDF CLAIM VERIFICATION
# ============================================================

def verify_claims(answer, context, source_map):

    prompt = f"""
You are an independent fact-checker.

Check whether the factual claims in the answer are supported
by the supplied PDF evidence.

PDF EVIDENCE:
{context}

ANSWER:
{answer}

RULES:

1. Check every important factual claim.
2. A claim must be directly supported by the evidence.
3. A citation must point to a source that supports the claim.
4. Do not use outside knowledge.
5. Do not accept unsupported assumptions.
6. Do not accept generalizations beyond the evidence.
7. Ignore headings and formatting.
8. Check numerical figures and units.
9. Different figures are not automatically contradictory.
10. Check whether figures refer to different reporting
    periods, definitions, populations, or measurements.
11. Distinguish houses from households.
12. Distinguish total injuries from serious injuries.

Available source IDs:
{json.dumps(source_map, indent=2)}

Return ONLY valid JSON:

{{
    "supported": true,
    "reason": "Brief explanation"
}}
"""

    try:

        response = ask_gemini(
            prompt,
            temperature=0,
            json_mode=True
        )

        result = extract_json(response)

        supported = result.get(
            "supported",
            False
        )

        if isinstance(supported, str):
            supported = supported.strip().lower() == "true"

        supported = supported is True

        reason = result.get(
            "reason",
            "No explanation provided."
        )

        print("\nClaim verification:")
        print(reason)

        return supported

    except Exception as error:

        print(
            "Claim verification failed:",
            error
        )

        return False


# ============================================================
# 11. STATISTICAL CONSISTENCY CHECKER
# ============================================================

def check_statistical_consistency(answer, context, source_map):

    print("\n" + "=" * 55)
    print("STATISTICAL CONSISTENCY CHECK")
    print("=" * 55)

    prompt = f"""
You are a statistical consistency auditor for
DisasterAssist Nepal.

Compare numerical statistics in the answer with
the original PDF evidence.

GENERATED ANSWER:
{answer}

PDF EVIDENCE:
{context}

AVAILABLE SOURCES:
{json.dumps(source_map, indent=2)}

TASKS:

1. Identify important numerical statistics.
2. Verify each statistic against its cited source.
3. Identify conflicting figures.
4. Identify compatible figures.
5. Identify repeated statistics.
6. Distinguish different measurements.
7. Preserve original source IDs.
8. Check units, reporting periods, geographic coverage,
   definitions, and population differences.

STRICT RULES:

A. APPROXIMATE FIGURES

Example:
8,896 deaths
Approximately 9,000 deaths

These are compatible if the second is a reasonable rounding
of the first.

B. DIFFERENT MEASUREMENTS

Example:
22,303 injured
22,303 seriously injured

These are not necessarily equivalent.

C. DIFFERENT REPORTING PERIODS

Statistics reported at different times may differ.
Do not automatically classify them as conflicts.

D. HOUSES AND HOUSEHOLDS

Houses and households are different units.
Do not classify them as equivalent without evidence.

E. DIFFERENT SOURCES

If two sources report different figures, check whether
they use different definitions, geographic coverage,
or reporting dates.

F. REPEATED STATISTICS

Identify statistics unnecessarily repeated in the answer.

G. UNSUPPORTED STATISTICS

Identify numbers that cannot be verified from their
cited evidence.

H. NO INVENTION

Do not invent explanations.
If the PDFs do not explain a difference, say so.

CLASSIFICATION TYPES:

CONFLICT:
Figures measure the same thing under comparable
definitions and periods but are incompatible.

COMPATIBLE:
Figures describe the same measurement and are consistent.

REPEATED:
The same statistic is unnecessarily repeated.

DIFFERENT_MEASUREMENT:
Figures describe different measurements or units.

UNSUPPORTED:
A figure is not supported by its cited PDF evidence.

NO_ISSUE:
No issue identified.

OVERALL STATUS:

CONSISTENT:
No unresolved conflicts or unsupported figures.

REVIEW_NEEDED:
Conflicts, unsupported figures, or other issues require
manual examination.

NO_STATISTICS:
No numerical statistics were found.

Return ONLY valid JSON:

{{
    "overall_status": "CONSISTENT",
    "findings": [
        {{
            "type": "COMPATIBLE",
            "metric": "Deaths",
            "figures": [
                "8,896 deaths [S1]",
                "Approximately 9,000 deaths [S2]"
            ],
            "explanation": "The second figure is a rounded approximation.",
            "sources": ["S1", "S2"]
        }}
    ],
    "summary": "Brief statistical assessment."
}}
"""

    try:

        response = ask_gemini(
            prompt,
            temperature=0,
            json_mode=True
        )

        result = extract_json(response)

        status = result.get(
            "overall_status",
            "REVIEW_NEEDED"
        )

        valid_statuses = [
            "CONSISTENT",
            "REVIEW_NEEDED",
            "NO_STATISTICS"
        ]

        if status not in valid_statuses:
            status = "REVIEW_NEEDED"

        findings = result.get(
            "findings",
            []
        )

        summary = result.get(
            "summary",
            "No summary provided."
        )

        print("\nOverall status:", status)

        if not findings:

            print("\nNo statistical issues identified.")

        else:

            print("\nStatistical findings:")

            for index, finding in enumerate(
                findings,
                start=1
            ):

                print(
                    f"\nFinding {index}: "
                    f"{finding.get('type', 'UNKNOWN')}"
                )

                print(
                    "Metric:",
                    finding.get("metric", "Unknown metric")
                )

                figures = finding.get("figures", [])

                if figures:
                    print("Figures:")

                    for figure in figures:
                        print(" -", figure)

                print(
                    "Explanation:",
                    finding.get(
                        "explanation",
                        "No explanation provided."
                    )
                )

                sources = finding.get("sources", [])

                valid_sources = [
                    source for source in sources
                    if source in source_map
                ]

                invalid_sources = [
                    source for source in sources
                    if source not in source_map
                ]

                if valid_sources:
                    print("Sources:", valid_sources)

                if invalid_sources:
                    print(
                        "Warning: Invalid source IDs:",
                        invalid_sources
                    )

        print("\nSummary:")
        print(summary)

        print("\n" + "=" * 55)

        return result

    except Exception as error:

        print(
            "\nStatistical consistency check failed:",
            error
        )

        print(
            "The original answer will remain unchanged."
        )

        return None


# ============================================================
# 12. GENERAL AI ANSWER
# ============================================================

def generate_general_answer(question):

    prompt = f"""
You are DisasterAssist Nepal, an AI assistant.

The user asked:

{question}

The available PDF documents do not contain sufficient
direct evidence to answer this question.

Answer using your general knowledge.

INSTRUCTIONS:

1. Answer the question clearly and accurately.
2. Do not pretend the answer came from PDFs.
3. Do not create fake PDF citations.
4. If the question concerns disasters in Nepal,
   provide Nepal-relevant information where possible.
5. If the question is unrelated to disasters,
   answer normally.
6. Mention uncertainty when necessary.

Start with:

DisasterAssist Nepal Answer:

Then provide the answer.

At the end, include:

Information source: General AI knowledge.
"""

    return ask_gemini(
        prompt,
        temperature=0.3
    )


# ============================================================
# 13. HYBRID ANSWER GENERATION
# ============================================================

def generate_hybrid_answer(question, context):

    prompt = f"""
You are DisasterAssist Nepal.

The PDFs contain PARTIAL evidence for the user's question.

QUESTION:
{question}

PDF EVIDENCE:
{context}

Create a HYBRID answer with two separate sections.

SECTION 1: pdf_answer

- Include ONLY information explicitly supported by PDFs.
- Answer the supported parts of the question.
- Cite every factual claim using [S1], [S2], etc.
- Do not use general knowledge in this section.
- If no part is supported, return an empty string.
- Avoid unnecessary statistical repetition.
- Preserve differing figures with their citations.
- Explain differences only when evidence supports it.

SECTION 2: general_answer

- Answer important parts not covered by the PDFs.
- Use general AI knowledge.
- Do not create PDF citations.
- Do not unnecessarily repeat PDF-supported information.
- Clearly distinguish this information from PDF findings.

IMPORTANT:

- Never mix general AI claims into the PDF section.
- Never present general knowledge as PDF evidence.
- Do not generalize one hazard subtype to all hazards.

Return ONLY valid JSON:

{{
    "pdf_answer": "PDF-supported information with citations",
    "general_answer": "Additional information from general AI"
}}
"""

    response = ask_gemini(
        prompt,
        temperature=0.2,
        json_mode=True
    )

    return extract_json(response)


# ============================================================
# 14. DISPLAY FUNCTIONS
# ============================================================

def display_pdf_answer(answer, context, source_map):

    print("\n" + "=" * 55)
    print("PDF MODE")
    print("=" * 55)

    citations_valid = validate_citations(
        answer,
        source_map
    )

    claims_supported = verify_claims(
        answer,
        context,
        source_map
    )

    check_statistical_consistency(
        answer,
        context,
        source_map
    )

    if not citations_valid or not claims_supported:

        print("\nThe generated answer did not pass verification.")

        print(
            "\nPlease check the retrieved PDF evidence "
            "and citations."
        )

        return

    print("\nDisasterAssist Nepal Answer:\n")
    print(answer)


def display_general_answer(answer):

    print("\n" + "=" * 55)
    print("GENERAL AI MODE")
    print("=" * 55)

    print("\n" + answer)


def display_hybrid_answer(result, context, source_map):

    pdf_answer = result.get(
        "pdf_answer",
        ""
    ).strip()

    general_answer = result.get(
        "general_answer",
        ""
    ).strip()

    print("\n" + "=" * 55)
    print("HYBRID MODE")
    print("=" * 55)

    # PDF-supported section

    if pdf_answer:

        print("\nPDF-supported information:")
        print("-" * 35)

        citations_valid = validate_citations(
            pdf_answer,
            source_map
        )

        claims_supported = verify_claims(
            pdf_answer,
            context,
            source_map
        )

        check_statistical_consistency(
            pdf_answer,
            context,
            source_map
        )

        if citations_valid and claims_supported:

            print(pdf_answer)

        else:

            print(
                "The PDF-generated section did not pass "
                "citation or claim verification."
            )

    else:

        print(
            "\nNo directly supported PDF information "
            "was generated."
        )

    # General AI section

    if general_answer:

        print("\nAdditional information from General AI:")
        print("-" * 35)

        print(general_answer)

        print(
            "\nNote: This section uses general AI knowledge, "
            "not verified PDF evidence."
        )


# ============================================================
# 15. MAIN DISASTER ASSISTANT
# ============================================================

def ask_disaster_assistant(question):

    print("\n" + "=" * 55)
    print("Processing your question...")
    print("=" * 55)

    try:

        # STEP 1: Retrieve PDF evidence

        documents = retrieve_documents(question)

        # STEP 2: No relevant documents

        if not documents:

            print("\nNo relevant PDF evidence found.")

            answer = generate_general_answer(question)

            display_general_answer(answer)

            return

        # STEP 3: Build PDF context

        context, source_map = build_document_context(
            documents
        )

        # STEP 4: Classify PDF evidence

        print("\nClassifying PDF evidence coverage...")

        classification = classify_pdf_evidence(
            question,
            context
        )

        print(
            "\nPDF evidence coverage:",
            classification
        )

        # STEP 5: IMPORTANT - Handle UNKNOWN

        if classification == "UNKNOWN":

            print(
                "\nEvidence classification unavailable."
            )

            print(
                "Mode selection cancelled because "
                "PDF evidence could not be classified."
            )

            print(
                "Please try asking the question again."
            )

            return

        # STEP 6: Select answer mode

        if classification == "FULL":

            selected_mode = "PDF"

        elif classification == "PARTIAL":

            selected_mode = "HYBRID"

        elif classification == "NONE":

            selected_mode = "GENERAL AI"

        else:

            print("\nUnexpected classification result.")
            print("Please try again.")

            return

        print(
            "\nSelected mode:",
            selected_mode
        )

        # PDF MODE

        if selected_mode == "PDF":

            answer = generate_pdf_answer(
                question,
                context
            )

            display_pdf_answer(
                answer,
                context,
                source_map
            )

        # HYBRID MODE

        elif selected_mode == "HYBRID":

            result = generate_hybrid_answer(
                question,
                context
            )

            display_hybrid_answer(
                result,
                context,
                source_map
            )

        # GENERAL AI MODE

        elif selected_mode == "GENERAL AI":

            answer = generate_general_answer(
                question
            )

            display_general_answer(answer)

    except Exception as error:

        print("\nAn error occurred:")
        print(error)

        print(
            "\nPlease check your API key, model name, "
            "database connection, and installed packages."
        )


# ============================================================
# 16. INTERACTIVE TERMINAL
# ============================================================

def main():

    print("\n" + "=" * 55)
    print("       DisasterAssist Nepal")
    print("=" * 55)

    print("Automatic source selection enabled.")

    print("\nAvailable modes:")
    print("1. PDF Mode")
    print("2. Hybrid Mode")
    print("3. General AI Mode")

    print("\nDistance threshold:", DISTANCE_THRESHOLD)

    print("\nDisasterAssist Nepal is ready!")

    print("\n" + "=" * 55)
    print("Ask disaster-related questions about Nepal")
    print("PDF + HYBRID + GENERAL AI MODE")
    print("Type 'exit' to stop")
    print("=" * 55)

    while True:

        try:

            question = input(
                "\nAsk a disaster-related question: "
            ).strip()

        except (KeyboardInterrupt, EOFError):

            print(
                "\n\nThank you for using DisasterAssist Nepal!"
            )

            break

        if question.lower() == "exit":

            print(
                "\nThank you for using DisasterAssist Nepal!"
            )

            break

        if not question:

            print("Please enter a question.")
            continue

        ask_disaster_assistant(question)


if __name__ == "__main__":
    main()
