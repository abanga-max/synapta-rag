import os
import re
import json
import glob
from collections import defaultdict

import numpy as np
import pandas as pd
import streamlit as st
from openai import OpenAI

# =====================================================================
# CONFIG -- same paths/settings as compare_search_small.py
# =====================================================================
BASE_DIR = os.environ.get("SYNAPTA_BASE_DIR", r"C:\Users\Amanjot B\Desktop\SYNAPTA")
PARENT_OUTPUT_DIR = os.environ.get(
    "SYNAPTA_OUTPUT_DIR",
    os.path.join(BASE_DIR, "PDF_Outputs_Parse_Chunk"),
)
RUN_POINTER_PATH = os.path.join(PARENT_OUTPUT_DIR, "current_run.json")
SCORE_APPROVAL_THRESHOLD = 0.70

# NOTE: move this to an environment variable / secrets file before sharing
# this app with anyone else -- an API key hardcoded in source is a leak risk.
os.environ.setdefault(
    "OPENAI_API_KEY",
    "FAKEsk-proj-wlb6Q9NutduhatNfklEa58XAr3BZBXVIVna--p_eyKEnbMCqQMNgcszIzE5zSgQ3-ax19cvtgMT3BlbkFJ3DWwxeeklVcccBcOYsbJpIOpDdIJeeWGHHWuX2W3Xw_VHfYYalrKdZQsrhyeEnthLFQKpczK4A",
)
client = OpenAI()

QUESTION_PREFIXES = [
    r"^what is\s+",
    r"^what are\s+",
    r"^what does\s+",
    r"^explain\s+",
    r"^describe\s+",
    r"^define\s+",
    r"^tell me about\s+",
    r"^can you explain\s+",
    r"^could you explain\s+",
    r"^can you tell me about\s+",
    r"^give me information (on|about)\s+",
    r"^show me\s+",
    r"^summarize\s+",
]

NAV_PAGES = ["Search"]

# Reference types that are glossary/system-name style codes (component
# names, tree structure ids, API name fragments, Application Engine
# process names, search definitions). These never resolve to a real
# section in the corpus, so they're filtered out here as a second line
# of defense on top of the parser-side filtering in folder_trial2.py --
# this matters if you're pointed at an older references.json / embeddings
# file that hasn't been regenerated yet.
NOISY_REF_TYPES = {
    "component_reference",
    "tree_structure",
    "search_definition",
    "api_reference",
    "process_reference",
}


# =====================================================================
# CORE LOGIC (retrieval / scoring)
# =====================================================================
def cosine_similarity(v1, v2):
    v1 = np.array(v1)
    v2 = np.array(v2)
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    return float(dot_product / (norm_v1 * norm_v2))


def normalize_query_for_title_match(text):
    cleaned = text.strip().lower()
    for pattern in QUESTION_PREFIXES:
        cleaned = re.sub(pattern, "", cleaned)
    return cleaned.rstrip("?").strip()


def is_title_match(cleaned_query, title):
    if not cleaned_query or not title:
        return False
    title_lower = title.lower()
    return cleaned_query in title_lower or title_lower in cleaned_query


def find_embeddings_file_for_folder(doc_folder_path, run_id):
    run_specific_path = os.path.join(doc_folder_path, f"chunks_with_embeddings_small_{run_id}.json")
    if os.path.exists(run_specific_path):
        return run_specific_path
    candidates = glob.glob(os.path.join(doc_folder_path, "chunks_with_embeddings_small_*.json"))
    if not candidates:
        return None
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


@st.cache_data(show_spinner=False)
def load_all_chunks(parent_output_dir, run_id):
    all_chunks = []
    if not os.path.exists(parent_output_dir):
        return all_chunks

    subfolders = [f for f in os.listdir(parent_output_dir) if os.path.isdir(os.path.join(parent_output_dir, f))]
    for folder_name in subfolders:
        doc_folder_path = os.path.join(parent_output_dir, folder_name)
        embeddings_path = find_embeddings_file_for_folder(doc_folder_path, run_id)
        if not embeddings_path:
            continue
        with open(embeddings_path, "r", encoding="utf-8") as f:
            try:
                chunks_data = json.load(f)
            except Exception:
                continue
        for chunk in chunks_data:
            if "embedding" not in chunk:
                continue
            chunk["_source_folder"] = folder_name
            chunk["_source_file"] = os.path.basename(embeddings_path)
            all_chunks.append(chunk)
    return all_chunks


@st.cache_data(show_spinner=False)
def load_tables_images_and_references(parent_output_dir, source_folder):
    tables_path = os.path.join(parent_output_dir, source_folder, "tables.json")
    images_path = os.path.join(parent_output_dir, source_folder, "images.json")
    references_path = os.path.join(parent_output_dir, source_folder, "references.json")

    tables_by_id, images_by_id, references_by_id = {}, {}, {}

    if os.path.exists(tables_path):
        with open(tables_path, "r", encoding="utf-8") as f:
            for t in json.load(f):
                tables_by_id[t["table_id"]] = t
    if os.path.exists(images_path):
        with open(images_path, "r", encoding="utf-8") as f:
            for img in json.load(f):
                images_by_id[img["image_id"]] = img
    if os.path.exists(references_path):
        with open(references_path, "r", encoding="utf-8") as f:
            for ref in json.load(f):
                references_by_id[ref["reference_id"]] = ref

    return tables_by_id, images_by_id, references_by_id


def build_navigation_index(all_chunks):
    tree = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for chunk in all_chunks:
        metadata = chunk.get("metadata", {})
        chapter = metadata.get("chapter") or "(no chapter)"
        section = metadata.get("section") or "(no section)"
        subsection = metadata.get("subsection") or "(general)"
        tree[chapter][section][subsection].append(chunk)
    return tree


def _table_page_num(table):
    page = table.get("page")
    if isinstance(page, (int, float)):
        return page
    if isinstance(page, list) and page:
        return page[0]
    return 0


# =====================================================================
# TABLE MERGING
# =====================================================================
def merge_related_tables(tables_by_id):
    by_headers = defaultdict(list)
    for tid, table in tables_by_id.items():
        headers_key = tuple(h.strip().lower() for h in (table.get("headers") or []) if str(h).strip())
        by_headers[headers_key].append((tid, table))

    lookup = {}
    groups = {}
    counter = 0

    for headers_key, items in by_headers.items():
        if not headers_key or len(items) == 1:
            for tid, table in items:
                group_key = f"single::{tid}"
                lookup[tid] = group_key
                groups[group_key] = {
                    "source_ids": [tid],
                    "headers": table.get("headers") or [],
                    "rows": table.get("rows") or [],
                    "pages": [table.get("page", "?")],
                    "merged": False,
                }
            continue

        items_sorted = sorted(items, key=lambda kv: _table_page_num(kv[1]))
        counter += 1
        group_key = f"merged::{counter}"
        combined_rows, pages, source_ids = [], [], []
        for tid, table in items_sorted:
            combined_rows.extend(table.get("rows") or [])
            pages.append(table.get("page", "?"))
            source_ids.append(tid)
            lookup[tid] = group_key
        groups[group_key] = {
            "source_ids": source_ids,
            "headers": items_sorted[0][1].get("headers") or [],
            "rows": combined_rows,
            "pages": pages,
            "merged": True,
        }

    return lookup, groups


def _build_dataframe(headers, rows):
    if not rows:
        return None
    max_len = max([len(r) for r in rows] + [len(headers)])
    norm_rows = [list(r) + [None] * (max_len - len(r)) for r in rows]
    if headers and len(headers) == max_len:
        columns = list(headers)
    elif headers:
        columns = (list(headers) + [f"Column {i + 1}" for i in range(max_len)])[:max_len]
    else:
        columns = [f"Column {i + 1}" for i in range(max_len)]
    return pd.DataFrame(norm_rows, columns=columns)


def render_table_group(group, caption=None, key_suffix=""):
    headers = group.get("headers") or []
    rows = group.get("rows") or []
    pages = group.get("pages") or []

    if caption:
        st.markdown(f"*{caption}*")

    if group.get("merged"):
        st.caption(
            f"Combined from {len(group['source_ids'])} parts spanning pages "
            f"{', '.join(str(p) for p in pages)} -- shown here as one continuous table."
        )
    elif pages:
        st.caption(f"Page {pages[0]}")

    if not rows:
        st.info("This table has no row data available.")
        return

    try:
        df = _build_dataframe(headers, rows)
        st.dataframe(df, use_container_width=True, hide_index=True, key=f"tbl_{key_suffix}")
    except Exception as e:
        st.warning(f"Could not render as a table ({e}); showing raw data instead.")
        st.json(rows)


# =====================================================================
# NAVIGATION -- cohesive breadcrumb rendering
# =====================================================================
def build_chunk_nav_map(unified_results):
    nav_map = {}
    for match in unified_results:
        chunk_id = match["chunk_id"]
        if chunk_id in nav_map:
            continue
        raw_paths = match.get("nav_paths") or []
        deduped = []
        for p in sorted(set(p.strip() for p in raw_paths if p and p.strip()), key=len, reverse=True):
            if not any(p in longer for longer in deduped):
                deduped.append(p)
        nav_map[chunk_id] = {
            "chapter": match.get("chapter", ""),
            "section": match.get("section", ""),
            "subsection": match.get("subsection", ""),
            "extra_paths": deduped,
        }
    return nav_map


def render_navigation(nav_info):
    crumb_parts = [p for p in [nav_info.get("chapter"), nav_info.get("section"), nav_info.get("subsection")] if p]
    breadcrumb = " \u203a ".join(crumb_parts)
    if breadcrumb:
        st.caption(f"\U0001F9ED {breadcrumb}")
    extra_paths = nav_info.get("extra_paths") or []
    if extra_paths:
        with st.expander("Additional navigation context", expanded=False):
            for p in extra_paths:
                st.caption(p)


# =====================================================================
# REFERENCE RESOLUTION -- pull actual content, not just an ID
#
# "external" references (from the `See "X" (Book Name)` pattern) were
# previously always treated as outside the corpus, even when "Book Name"
# was actually another PDF you'd already parsed into its own folder
# (e.g. target_doc "Application Fundamentals" matching the folder
# peoplesoft_application_fundamentals). Now we first try to match
# target_doc against the other document folders present in this corpus;
# only if no such folder exists do we treat it as genuinely external.
# =====================================================================
def _normalize_folder_name(text):
    return re.sub(r'[^a-z0-9]+', '', (text or "").lower())


def find_matching_source_folder(target_doc, source_folders):
    """Fuzzy-match a reference's target_doc (e.g. 'Application Fundamentals')
    against the corpus's actual folder names (e.g.
    'peoplesoft_application_fundamentals'), so external references can be
    resolved within the corpus when the referenced document is present."""
    target_norm = _normalize_folder_name(target_doc)
    if not target_norm:
        return None

    best_folder = None
    best_len = 0
    for folder in source_folders:
        folder_norm = _normalize_folder_name(folder)
        if not folder_norm:
            continue
        if target_norm in folder_norm or folder_norm in target_norm:
            if len(folder_norm) > best_len:
                best_folder = folder
                best_len = len(folder_norm)
    return best_folder


def resolve_reference_across_corpus(ref, all_chunks, source_folder):
    """
    Resolve a reference to an actual chunk of content.
    - Non-external reference types only ever search the same document
      (source_folder), same as before.
    - External references first try to match target_doc to one of the
      OTHER documents already present in this corpus. If a match is found,
      the reference is resolved against that document instead of being
      assumed unavailable. If no matching document exists in the corpus,
      it stays genuinely external (returns None).
    """
    title = ref.get("title", "")
    ref_type = ref.get("type")
    target_doc = ref.get("target_doc", "")

    search_title = title
    candidate_folders = [source_folder]

    if ref_type == "external":
        # Title was stored as "Section Title (Book Name)" -- strip the
        # trailing "(Book Name)" so we match on the actual section title.
        m = re.match(r'^(.*)\s*\(([^)]+)\)\s*$', title)
        if m:
            search_title = m.group(1).strip()

        all_source_folders = sorted({
            c.get("_source_folder", "") for c in all_chunks if c.get("_source_folder")
        })
        matched_folder = find_matching_source_folder(target_doc, all_source_folders)
        if not matched_folder:
            return None  # genuinely external -- no matching document in this corpus
        candidate_folders = [matched_folder]

    cleaned_title = normalize_query_for_title_match(search_title)
    if not cleaned_title:
        return None

    best_chunk = None
    best_score = 0
    for chunk in all_chunks:
        if chunk.get("_source_folder") not in candidate_folders:
            continue
        metadata = chunk.get("metadata", {})
        sub = metadata.get("subsection", "")
        sec = metadata.get("section", "")
        sub_match = is_title_match(cleaned_title, sub)
        sec_match = is_title_match(cleaned_title, sec)
        if not (sub_match or sec_match):
            continue
        score = len(sub) if sub_match else len(sec)
        if score > best_score:
            best_chunk = chunk
            best_score = score

    if not best_chunk:
        return None

    metadata = best_chunk.get("metadata", {})
    return {
        "chunk_id": best_chunk.get("chunk_id"),
        "source_folder": best_chunk.get("_source_folder"),
        "section": metadata.get("section", ""),
        "subsection": metadata.get("subsection", ""),
        "content": "\n".join(best_chunk.get("content", [])),
    }


# =====================================================================
# LLM ANSWER GENERATION
# =====================================================================
def generate_llm_answer_sections(query, unified_results):
    if not unified_results:
        return {
            "sections": [{
                "heading": "", "text": "No supporting content was retrieved, so no answer could be generated.",
                "image_ids": [], "image_captions": {}, "table_ids": [], "table_captions": {}, "chunk_id": "",
            }],
            "references": [],
        }

    context_blocks = []
    for match in unified_results:
        header = (
            f"[Chunk ID: {match['chunk_id']} | Chapter: {match['chapter']} | "
            f"Section: {match['section'] or '(none)'} | "
            f"Subsection: {match['subsection'] or '(none)'}]\n"
            f"Images Associated: {match['image_ids'] if match['image_ids'] else 'None'}\n"
            f"Tables Associated: {match['table_ids'] if match['table_ids'] else 'None'}\n"
            f"References (internal): {match['ref_internal'] if match['ref_internal'] else 'None'}\n"
            f"References (external): {match['ref_external'] if match['ref_external'] else 'None'}"
        )
        context_blocks.append(f"{header}\n\nContent:\n{match['content']}")
    context_text = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a documentation assistant. Answer the user's question using ONLY "
        "the provided context blocks. Each block is labeled with its chapter/"
        "section/subsection, plus any Images, Tables, and References associated "
        "with that specific chunk. If the context does not contain enough "
        "information to answer, say so plainly instead of guessing.\n\n"
        "Respond with ONLY a single JSON object -- no markdown code fences, no "
        "commentary before or after -- matching exactly this schema:\n"
        "{\n"
        '  "sections": [\n'
        "    {\n"
        '      "heading": "short heading or empty string",\n'
        '      "text": "one or two paragraphs, in your own words",\n'
        '      "image_ids": ["IMG_xxxxxx", ...],\n'
        '      "image_captions": {"IMG_xxxxxx": "one sentence describing what this image shows and why it is relevant here"},\n'
        '      "table_ids": ["TABLE_xxxxxx", ...],\n'
        '      "table_captions": {"TABLE_xxxxxx": "one or two sentences explaining what this table contains and how it relates to the text"},\n'
        '      "chunk_id": "CHUNK_xxxxxx"  <-- Must match the specific Chunk ID this section is built from\n'
        "    }\n"
        "  ],\n"
        '  "references": ["REF_xxxxxx", ...]\n'
        "}\n\n"
        "Break the answer into one section per idea/topic (usually one per "
        "chunk you draw from). Associate the exact 'chunk_id' where you found the information. "
        "Only put an image_id or table_id in a section if that specific image/table is "
        "genuinely what that section's text is describing -- every id you include in "
        "image_ids/table_ids MUST have a matching entry in image_captions/table_captions. "
        "Put ONLY relevant reference ids into the top-level \"references\" list."
    )
    user_prompt = f"Question: {query}\n\nContext:\n{context_text}"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content

    def _normalize(parsed):
        for section in parsed.get("sections", []):
            section.setdefault("image_captions", {})
            section.setdefault("table_captions", {})
        return parsed

    try:
        parsed = json.loads(raw)
        if "sections" not in parsed:
            raise ValueError("missing 'sections' key")
        return _normalize(parsed)
    except Exception:
        cleaned = re.sub(r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
        try:
            parsed = json.loads(cleaned)
            if "sections" in parsed:
                return _normalize(parsed)
        except Exception:
            pass
        return {
            "sections": [{
                "heading": "", "text": raw, "image_ids": [], "image_captions": {},
                "table_ids": [], "table_captions": {}, "chunk_id": "",
            }],
            "references": [],
        }


def summarize_resolved_references(client, references_data):
    """Resolved internal references currently carry the RAW matched chunk text,
    which can be bulky and reads like a copy-paste. This does one batched LLM
    call across all resolved references at once (not one call per reference)
    and asks for a short, paraphrased summary of each -- in the model's own
    words, not lifted sentences -- so the UI can show something readable
    instead of a wall of copied text."""
    resolvable = {rid: ref for rid, ref in references_data.items() if ref.get("resolved")}
    if not resolvable:
        return references_data

    blocks = []
    for rid, ref in resolvable.items():
        resolved = ref["resolved"]
        blocks.append(
            f"[{rid}] Title: {ref.get('title', '')}\n"
            f"Section: {resolved.get('section', '')} > Subsection: {resolved.get('subsection', '')}\n"
            f"Raw source text:\n{resolved['content']}"
        )
    context_text = "\n\n---\n\n".join(blocks)

    system_prompt = (
        "You will be given several reference blocks, each with an ID and the raw "
        "source text it points to. For EACH reference ID, write a short summary "
        "(2-4 sentences) explaining what that section covers, IN YOUR OWN WORDS. "
        "Do not copy sentences verbatim from the raw source text -- paraphrase "
        "and condense it so someone gets the gist without reading the whole "
        "original passage. Respond with ONLY a JSON object mapping each "
        "reference ID to its summary string -- no commentary, no markdown "
        "fences. Example: {\"REF_xxxxxx\": \"summary here\"}"
    )

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": context_text},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content
        try:
            summaries = json.loads(raw)
        except Exception:
            cleaned = re.sub(r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
            summaries = json.loads(cleaned)
    except Exception:
        summaries = {}

    for rid, ref in resolvable.items():
        summary = summaries.get(rid)
        if summary:
            ref["resolved"]["summary"] = summary

    return references_data


def run_search(query, all_chunks):
    cleaned_query = normalize_query_for_title_match(query)

    query_response = client.embeddings.create(model="text-embedding-3-small", input=query)
    query_vector = query_response.data[0].embedding

    all_scored_chunks = []
    for chunk in all_chunks:
        metadata = chunk.get("metadata", {})
        similarity = cosine_similarity(query_vector, chunk["embedding"])

        sub_title = metadata.get("subsection", "")
        sec_title = metadata.get("section", "")
        matched_subsection = is_title_match(cleaned_query, sub_title)
        matched_section = is_title_match(cleaned_query, sec_title)
        if matched_subsection or matched_section:
            similarity = max(similarity, 0.9999)

        nav_paths = metadata.get("navigation_paths", [])

        all_scored_chunks.append({
            "chunk_id": chunk.get("chunk_id", "unknown"),
            "source_folder": chunk.get("_source_folder", ""),
            "similarity": similarity,
            "matched_subsection": matched_subsection,
            "matched_section": matched_section,
            "chapter": metadata.get("chapter", ""),
            "section": sec_title,
            "subsection": sub_title,
            "nav_paths": nav_paths,
            "ref_internal": chunk.get("reference_ids", []),
            "ref_external": chunk.get("external_reference_ids", []),
            "image_ids": chunk.get("image_ids", []),
            "table_ids": chunk.get("table_ids", []),
            "pages": metadata.get("pages", [0]),
            "content": "\n".join(chunk.get("content", [])),
        })

    all_scored_chunks.sort(key=lambda x: x["similarity"], reverse=True)

    result = {
        "mode": None, "unified_results": [], "sections": [], "references": [],
        "tables_lookup": {}, "table_groups": {}, "images": {}, "references_data": {},
        "target_folder": None, "chunk_nav_map": {},
    }
    if not all_scored_chunks:
        return result

    top_match = all_scored_chunks[0]
    target_section = top_match["section"]
    target_subsection = top_match["subsection"]
    target_folder = top_match["source_folder"]
    highest_score = top_match["similarity"]
    result["target_folder"] = target_folder

    unified_results = []
    if highest_score >= 0.9999:
        if top_match["matched_subsection"] and target_subsection:
            result["mode"] = f"Subsection Title Match: '{target_subsection}'"
            for chunk in all_scored_chunks:
                if (chunk["subsection"] == target_subsection and chunk["section"] == target_section
                        and chunk["source_folder"] == target_folder and chunk["similarity"] >= SCORE_APPROVAL_THRESHOLD):
                    unified_results.append(chunk)
        else:
            result["mode"] = f"Section Title Match: '{target_section}'"
            for chunk in all_scored_chunks:
                if chunk["section"] == target_section and chunk["source_folder"] == target_folder and chunk["similarity"] >= SCORE_APPROVAL_THRESHOLD:
                    unified_results.append(chunk)
        unified_results.sort(key=lambda x: x["pages"][0] if isinstance(x["pages"], list) and x["pages"] else 0)
    else:
        result["mode"] = "Specific Question (semantic match)"
        for chunk in all_scored_chunks:
            if chunk["similarity"] >= SCORE_APPROVAL_THRESHOLD:
                unified_results.append(chunk)
        unified_results.sort(key=lambda x: x["similarity"], reverse=True)

    result["unified_results"] = unified_results
    if not unified_results:
        result["closest_miss"] = top_match
        return result

    result["chunk_nav_map"] = build_chunk_nav_map(unified_results)

    parsed = generate_llm_answer_sections(query, unified_results)
    sections = parsed.get("sections", [])
    reference_ids = parsed.get("references", [])
    result["sections"] = sections

    mentioned_image_ids = sorted({iid for s in sections for iid in s.get("image_ids", [])})
    mentioned_table_ids = sorted({tid for s in sections for tid in s.get("table_ids", [])})

    tables_by_id, images_by_id, references_by_id = load_tables_images_and_references(PARENT_OUTPUT_DIR, target_folder)

    if mentioned_image_ids:
        result["images"] = {
            iid: os.path.join(PARENT_OUTPUT_DIR, target_folder, "images", f"{iid}.png")
            for iid in mentioned_image_ids if iid in images_by_id
        }

    if mentioned_table_ids:
        relevant_tables = {tid: tables_by_id[tid] for tid in mentioned_table_ids if tid in tables_by_id}
        lookup, groups = merge_related_tables(relevant_tables)
        result["tables_lookup"] = lookup
        result["table_groups"] = groups

    references_data = {}
    for rid in reference_ids:
        ref = references_by_id.get(rid)
        if not ref:
            continue

        # Second line of defense: skip glossary/system-name style
        # reference types even if they slipped through from an older
        # references.json that hasn't been regenerated with the parser
        # fix yet. These never resolve to a real section anyway.
        if ref.get("type") in NOISY_REF_TYPES:
            continue

        ref = dict(ref)
        ref["resolved"] = resolve_reference_across_corpus(ref, all_chunks, target_folder)

        # If it's an "internal"-style reference but we still couldn't
        # resolve it to any section, don't bother showing it -- it
        # would just render as another "could not match" dead end.
        # External references are kept either way: resolved means we
        # found the referenced document in this corpus; unresolved means
        # it's genuinely outside the corpus, which is still worth showing.
        if ref.get("type") != "external" and not ref["resolved"]:
            continue

        references_data[rid] = ref
    references_data = summarize_resolved_references(client, references_data)
    result["references_data"] = references_data
    result["references"] = list(references_data.keys())

    return result


# =====================================================================
# RENDER
# =====================================================================
def render_sections(sections, images, tables_lookup, table_groups, chunk_nav_map):
    rendered_groups = set()
    rendered_images = set()
    rendered_nav_chunks = set()

    for i, section in enumerate(sections):
        heading = (section.get("heading") or "").strip()
        text = (section.get("text") or "").strip()
        sec_chunk_id = section.get("chunk_id", "")
        image_captions = section.get("image_captions", {}) or {}
        table_captions = section.get("table_captions", {}) or {}

        if heading:
            st.markdown(f"#### {heading}")

        if sec_chunk_id in chunk_nav_map and sec_chunk_id not in rendered_nav_chunks:
            render_navigation(chunk_nav_map[sec_chunk_id])
            rendered_nav_chunks.add(sec_chunk_id)

        if text:
            st.markdown(text)

        for iid in section.get("image_ids", []):
            if iid in rendered_images or iid not in images:
                continue
            img_path = images[iid]
            rendered_images.add(iid)
            caption_text = image_captions.get(iid)
            if os.path.exists(img_path):
                col = st.columns([1, 2, 1])[1]
                with col:
                    if caption_text:
                        st.markdown(f"*{caption_text}*")
                    st.image(img_path, caption=iid, use_container_width=True)
            else:
                st.warning(f"{iid}: image file not found at {img_path}")

        for tid in section.get("table_ids", []):
            group_key = tables_lookup.get(tid)
            if not group_key or group_key in rendered_groups:
                continue
            rendered_groups.add(group_key)
            render_table_group(table_groups[group_key], caption=table_captions.get(tid), key_suffix=f"{i}_{group_key}")

        st.divider()


def render_references(references_data):
    if not references_data:
        return

    for rid, ref in references_data.items():
        kind = "External" if ref.get("type") == "external" else "Internal"
        target = f" \u2192 {ref['target_doc']}" if ref.get("target_doc") else ""
        st.markdown(f"**{rid}** ({kind}, `{ref.get('type', '?')}`, page {ref.get('page', '?')}): {ref.get('title', '(no title)')}{target}")

        resolved = ref.get("resolved")
        if resolved:
            with st.expander(f"View extracted content \u2014 {resolved['section'] or resolved['subsection'] or resolved['chunk_id']}"):
                if ref.get("type") == "external" and resolved.get("source_folder"):
                    st.caption(f"\U0001F4C4 Found in corpus document: {resolved['source_folder']}")
                if resolved["subsection"]:
                    st.caption(f"Section: {resolved['section']} \u203a Subsection: {resolved['subsection']}")
                summary = resolved.get("summary")
                if summary:
                    st.markdown(summary)
                    with st.expander("Show original section text"):
                        st.markdown(resolved["content"])
                else:
                    # Summarization didn't come back for this one (e.g. API hiccup)
                    # -- fall back to raw content rather than showing nothing.
                    st.markdown(resolved["content"])
        elif ref.get("type") == "external":
            st.caption("External reference \u2014 source PDF not available in this corpus yet.")
        # Note: internal references that failed to resolve are filtered out
        # before they ever reach this function (see run_search), so the old
        # "Could not match this reference..." fallback branch is no longer
        # needed here -- there's nothing left to show a dead end for.


# =====================================================================
# STREAMLIT UI
# =====================================================================
st.set_page_config(page_title="SYNAPTA Document Search", layout="wide")

if "history" not in st.session_state:
    st.session_state.history = []
if "active_query" not in st.session_state:
    st.session_state.active_query = ""
if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Search"

run_id = None
if os.path.exists(RUN_POINTER_PATH):
    with open(RUN_POINTER_PATH, "r", encoding="utf-8") as f:
        run_id = json.load(f).get("run_id")

if not os.path.exists(PARENT_OUTPUT_DIR):
    st.error(f"Parent output directory not found: {PARENT_OUTPUT_DIR}")
    st.stop()

with st.spinner("Loading embedded chunks..."):
    all_chunks = load_all_chunks(PARENT_OUTPUT_DIR, run_id)

if not all_chunks:
    st.error("No embedded chunks found. Run download_batch_openAI.py first.")
    st.stop()

nav_tree = build_navigation_index(all_chunks)
source_folders = sorted({c.get("_source_folder", "") for c in all_chunks})

st.title("\U0001F4DA SYNAPTA Document Search")
st.caption(
    f"{len(all_chunks)} chunks across {len(source_folders)} document(s)"
    + (f" \u00b7 run `{run_id}`" if run_id else "")
    + "  \u00b7  " + " / ".join(source_folders)
)
st.divider()

query = st.text_input(
    "Enter your search question:",
    value=st.session_state.active_query,
    placeholder="e.g. What is the Tree Builder Run Control Page",
)
search_clicked = st.button("Search", type="primary")

if search_clicked and query.strip():
    st.session_state.active_query = query.strip()

    if query.strip() not in st.session_state.history:
        st.session_state.history.insert(0, query.strip())
        st.session_state.history = st.session_state.history[:20]

    with st.spinner("Searching and generating answer..."):
        result = run_search(query.strip(), all_chunks)

    if not result["unified_results"]:
        st.warning(f"No results passed the {SCORE_APPROVAL_THRESHOLD} score threshold.")
        if "closest_miss" in result:
            miss = result["closest_miss"]
            st.caption(
                f"Closest match: {miss['chunk_id']} in section '{miss['section']}' "
                f"/ subsection '{miss['subsection']}' at score {miss['similarity']:.4f}"
            )
    else:
        st.info(f"\U0001F3AF {result['mode']}  |  {len(result['unified_results'])} chunk(s) used")

        st.subheader("\U0001F916 Answer")
        render_sections(
            result["sections"],
            result["images"],
            result["tables_lookup"],
            result["table_groups"],
            result["chunk_nav_map"],
        )

        if result["references_data"]:
            st.subheader("\U0001F517 References")
            render_references(result["references_data"])

        with st.expander(f"\U0001F4C4 Retrieved chunks ({len(result['unified_results'])}) \u2014 raw content"):
            for match in result["unified_results"]:
                st.markdown(f"**{match['chunk_id']}** \u2014 Score: `{match['similarity']:.4f}` \u2014 Page(s): {match['pages']}")
                st.caption(f"Chapter: {match['chapter']} | Section: {match['section']} | Subsection: {match['subsection']}")
                st.text(match["content"])
                st.divider()
elif search_clicked:
    st.warning("Enter a question first.")
