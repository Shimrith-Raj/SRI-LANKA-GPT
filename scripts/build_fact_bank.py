#!/usr/bin/env python3
"""Build the V6 fact bank (data/facts/fact_bank.jsonl). Deterministic, no LLM calls.

Held-out eval/dev files are read only by the leak filter, never as a source of facts.

    python scripts/build_fact_bank.py
"""
from __future__ import annotations

import ast
import difflib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_master_sft import content_tokens, is_leaked, norm  # noqa: E402
from curated_knowledge_bank import CURATED_QA_BANK  # noqa: E402
from v5_knowledge_expansion import V5_ENTITY_CARDS, V5_GOLD_QA  # noqa: E402  (never V5_DEV_QA_80)

OUT = ROOT / "data/facts/fact_bank.jsonl"
MASTER = "data/sft/sri_lanka_sft_master.jsonl"
POLITICS = "data/sft/sri_lanka_politics_sft.jsonl"
HELD_OUT = [
    ROOT / "data/eval/sri_lanka_eval.jsonl",
    ROOT / "data/eval/sri_lanka_eval_v2.jsonl",
    ROOT / "data/eval/sri_lanka_eval_v3.jsonl",
    ROOT / "data/sft/sri_lanka_dev_qa.jsonl",
]
POL = "economy_governance_symbols"

# --------------------------------------------------------------------------
# Look-alike groups: (entity_type, "Name|alias;Name;...").  Neighbours in a list
# are the closest look-alikes (same era / region), so keep related names together.
# --------------------------------------------------------------------------
GROUPS = [
    ("king", "Pandukabhaya;Devanampiya Tissa;Dutugamunu|Dutthagamani;Valagamba|Vattagamani Abhaya;Vasabha;Mahasena;Kithsirimevan;Dhatusena;Kashyapa I|Kashyapa|Kassapa;Moggallana I|Moggallana;Aggabodhi"),
    ("king", "Vijayabahu I;Parakramabahu I;Nissanka Malla;Kalinga Magha|Magha;Parakramabahu II;Parakramabahu VI;Vijayabahu VI;Bhuvanekabahu VII;Mayadunne;Rajasinha I|Tikiri Bandara;Vimaladharmasuriya I;Senarat;Rajasinha II;Narendrasinha;Kirti Sri Rajasinha;Sri Vikrama Rajasinha"),
    ("queen", "Anula;Sivali;Lilavati;Kalyanavati;Dona Catherina|Kusumasana Devi;Viharamahadevi"),
    ("person", "Arahat Mahinda|Mahinda Thero;Theri Sanghamitta|Sanghamitta;Buddhaghosa;Anagarika Dharmapala;Henry Steel Olcott|Colonel Olcott;Migettuwatte Gunananda Thero;Weliwita Saranankara"),
    ("person", "Keppetipola|Keppetipola Disawe;Puran Appu;Gongalegoda Banda;Madduma Bandara;Ehelepola;Pilimatalawe"),
    ("person", "Martin Wickramasinghe;Shehan Karunatilaka;Ediriweera Sarachchandra;Kumaratunga Munidasa;Michael Ondaatje;Geoffrey Bawa;Lester James Peries;Ananda Samarakoon;W. D. Amaradeva|Amaradeva;Wally Bastian"),
    ("person", "Muttiah Muralitharan|Muralitharan;Kumar Sangakkara|Sangakkara;Mahela Jayawardene;Arjuna Ranatunga;Sanath Jayasuriya;Aravinda de Silva;Lasith Malinga;Duncan White;Susanthika Jayasinghe"),
    ("politician", "D. S. Senanayake;Dudley Senanayake;John Kotelawala;S. W. R. D. Bandaranaike;Sirimavo Bandaranaike;J. R. Jayewardene;Ranasinghe Premadasa;D. B. Wijetunga;Chandrika Kumaratunga|Chandrika Bandaranaike Kumaratunga;Mahinda Rajapaksa;Maithripala Sirisena;Gotabaya Rajapaksa;Ranil Wickremesinghe;Anura Kumara Dissanayake;Harini Amarasuriya;Sajith Premadasa;Dinesh Gunawardena;D. M. Jayaratne;William Gopallawa;Ratnasiri Wickremanayake;Gamini Dissanayake;Lalith Athulathmudali"),
    ("org", "United National Party|UNP;Sri Lanka Freedom Party|SLFP;Sri Lanka Podujana Peramuna|SLPP;Samagi Jana Balawegaya|SJB;National People's Power|NPP;Janatha Vimukthi Peramuna|JVP;Ilankai Tamil Arasu Kachchi;Tamil National Alliance;Lanka Sama Samaja Party|LSSP"),
    ("org", "Central Bank of Sri Lanka;Bank of Ceylon;People's Bank;Constitutional Council;Election Commission;Supreme Court"),
    ("stupa", "Thuparamaya;Ruwanwelisaya;Abhayagiriya|Abhayagiri Vihara|Abhayagiri;Jetavanaramaya;Mirisavetiya;Lankarama;Rankoth Vehera;Kiri Vehera"),
    ("monument", "Lovamahapaya|Brazen Palace;Samadhi Buddha;Isurumuniya;Kuttam Pokuna;Gal Vihara;Polonnaruwa Vatadage;Lankatilaka;Aukana Buddha;Buduruvagala"),
    ("temple", "Sri Dalada Maligawa|Temple of the Tooth|Temple of the Sacred Tooth Relic;Dambulla Cave Temple|Rangiri Dambulla;Aluvihara;Kelaniya Raja Maha Vihara|Kelaniya;Gangaramaya;Mihintale;Jaya Sri Maha Bodhi;Mahiyangana"),
    ("temple", "Nallur Kandaswamy Kovil|Nallur;Kataragama;Koneswaram|Thirukoneswaram;Thiruketheeswaram;Munneswaram;Naguleswaram"),
    ("site", "Anuradhapura;Polonnaruwa;Sigiriya;Dambadeniya;Yapahuwa;Kurunegala;Gampola;Kotte;Sitawaka;Kandy"),
    ("site", "Galle Fort|Galle Dutch Fort;Jaffna Fort;Trincomalee Fort|Fort Frederick;Batticaloa Fort;Star Fort Matara"),
    ("park", "Yala;Wilpattu;Udawalawe;Bundala;Kumana;Minneriya;Kaudulla;Wasgamuwa;Gal Oya;Horton Plains;Pigeon Island"),
    ("forest", "Sinharaja;Knuckles;Peak Wilderness;Kanneliya;Ritigala"),
    ("river", "Mahaweli;Kelani;Kalu Ganga;Walawe;Malwathu Oya|Malvathu Oya|Malwatu Oya;Deduru Oya;Gin Ganga;Nilwala;Kala Oya;Menik Ganga"),
    ("reservoir", "Parakrama Samudra;Minneriya Tank;Kala Wewa;Tissa Wewa;Basawakkulama|Abhaya Wewa;Nuwara Wewa;Kantale Tank;Kaudulla Tank;Yoda Wewa|Giant's Tank;Victoria Reservoir;Yoda Ela|Jaya Ganga"),
    ("waterfall", "Bambarakanda Falls|Bambarakanda;Diyaluma Falls|Diyaluma;Baker's Falls;St. Clair's Falls;Devon Falls;Dunhinda Falls|Dunhinda;Ravana Falls;Laxapana Falls"),
    ("mountain", "Pidurutalagala;Kirigalpotta;Totupola Kanda;Sri Pada|Adam's Peak;Namunukula;Knuckles Range;Ritigala Mountain"),
    ("landmark", "Nine Arch Bridge;Demodara Railway Loop|Demodara Loop;Lotus Tower|Nelum Kuluna;Independence Memorial Hall;Colombo Clock Tower"),
    ("place", "Colombo;Sri Jayawardenepura Kotte;Kandy City;Galle;Jaffna;Trincomalee;Batticaloa;Ratnapura;Nuwara Eliya;Badulla;Matara;Negombo;Hambantota;Puttalam"),
    ("place", "Ambalangoda;Ambalantota;Hikkaduwa;Beruwala;Koggala;Mirissa;Unawatuna;Arugam Bay;Nilaveli;Ella;Dambana;Dambulla;Pinnawala"),
    ("province", "Western Province;Central Province;Southern Province;Northern Province;Eastern Province;North Western Province|Wayamba;North Central Province;Uva Province;Sabaragamuwa Province"),
    ("district", "Colombo District;Gampaha District;Kalutara District;Kandy District;Matale District;Nuwara Eliya District;Galle District;Matara District;Hambantota District;Jaffna District;Kilinochchi District;Mannar District;Mullaitivu District;Vavuniya District;Ampara District;Batticaloa District;Trincomalee District;Kurunegala District;Puttalam District;Anuradhapura District;Polonnaruwa District;Badulla District;Moneragala District|Monaragala District;Ratnapura District;Kegalle District"),
    ("dish", "Kiribath|milk rice;Kottu Roti|Kottu;Pittu;Hoppers|Appa;String Hoppers|Indi Appa;Lamprais;Kola Kanda;Polos;Ambul Thiyal|Fish Ambul Thiyal;Godamba Roti;Pol Roti"),
    ("dish", "Lunu Miris;Pol Sambol;Seeni Sambol;Kiri Hodi"),
    ("dish", "Wattalappam;Kavum;Kokis;Kalu Dodol|Dodol;Aluwa;Mee Kiri;Kithul Treacle;Thambili"),
    ("spice", "Ceylon Cinnamon|Cinnamon;Cardamom;Black Pepper;Cloves;Nutmeg;Goraka;Pandan;Curry Leaves;Maldive Fish"),
    ("festival", "Vesak;Poson;Esala Perahera;Duruthu Perahera;Navam Perahera;Aluth Avurudu;Thai Pongal;Deepavali;Maha Shivaratri;Kataragama Esala Festival"),
    ("art", "Baila;Kandyan Dance;Low Country Dance;Sabaragamuwa Dance;Kolam;Nadagam;Nurti;Sokari"),
    ("chronicle", "Mahavamsa;Dipavamsa;Culavamsa;Rajavaliya;Thupavamsa"),
    ("law", "Colebrooke-Cameron Reforms;Donoughmore Constitution;Soulbury Constitution;1972 Constitution;1978 Constitution;Nineteenth Amendment|19th Amendment;Twentieth Amendment|20th Amendment;Twenty-First Amendment|21st Amendment;Twenty-Second Amendment|22nd Amendment;Thirteenth Amendment|13th Amendment"),
    ("date_event", "Kandyan Convention;Uva-Wellassa Rebellion|1818 Rebellion;Matale Rebellion|1848 Rebellion;Vijayaba Kollaya;Battle of Mulleriyawa;Battle of Danture;Battle of Randeniwela;1915 Riots;1953 Hartal;Black July;2004 Tsunami|Boxing Day Tsunami|Indian Ocean Tsunami;2022 Economic Crisis|Aragalaya"),
    ("date_event", "1996 Cricket World Cup;2014 ICC World Twenty20;1975 Cricket World Cup"),
    ("species", "Sri Lankan Leopard|leopard;Sri Lankan Elephant|Asian elephant;Sloth Bear;Toque Macaque;Purple-faced Langur;Fishing Cat;Blue Whale;Sperm Whale;Sri Lanka Junglefowl;Blue Magpie|Sri Lanka Blue Magpie"),
]

# Fallback type rules (first hit wins), applied to the entity name.
TYPE_RULES = [
    ("district", r"\bDistrict\b"), ("province", r"\bProvince\b"), ("park", r"National Park|Sanctuary"),
    ("forest", r"\bForest\b"), ("waterfall", r"\bFalls?\b"), ("river", r"\b(River|Ganga|Oya)\b"),
    ("reservoir", r"\b(Tank|Wewa|Reservoir|Samudra|Dam)\b"), ("mountain", r"\b(Mountain|Peak|Range)\b"),
    ("temple", r"\b(Temple|Kovil|Vihara|Viharaya|Mosque|Church|Devalaya)\b"),
    ("festival", r"\b(Festival|Perahera|Poya|New Year)\b"), ("king", r"^(King|Prince)\b"),
    ("queen", r"^Queen\b"), ("law", r"\b(Act|Amendment|Constitution|Ordinance)\b"),
    ("org", r"\b(Party|Bank|Council|Commission|Ministry|Department|Service|University|Authority|Front|Organi[sz]ation|Society|Movement|Association|Board)\b"),
    ("date_event", r"\b(Rebellion|Election|Elections|War|Battle|Riots?|Massacre|Crisis|Tsunami|Convention|Treaty|Cup)\b|^\d{4}\b"),
    ("place", r"\b(City|Town|Island|Village|Harbou?r|Beach|Fort)\b"),
    ("dish", r"\b(Roti|Sambol|Curry|Rice)\b"),
]
NO_FALLBACK_TYPES = {"other", "date_event", "law"}

BIG_NUM = r"\d[\d,]*(?:\.\d+)?"
MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
DATE_RE = re.compile(
    rf"\b\d{{1,2}}\s+{MONTHS}\s+\d{{3,4}}\b|\b{MONTHS}\s+\d{{4}}\b|\b\d{{1,4}}\s*[–-]\s*\d{{1,4}}\s*(?:BCE|CE)\b"
    rf"|\b\d{{1,4}}\s*(?:BCE|CE|BC|AD)\b|\b(?:1[0-9]{{3}}|20[0-9]{{2}})\b|\b\d{{1,2}}(?:st|nd|rd|th)[ -]century(?:\s+(?:BCE|CE))?\b"
)
UNITS = r"(?:metres?|meters?|kilometres?|kilometers?|km|m\b|feet|ft\b|percent|%|seats?|districts?|provinces?|years?|votes?|wickets?|runs?|reservoirs?|tanks?|canals?|caves?|statues?|months?|days?|million|billion|square (?:kilometres|meters|metres|km))"
WORD_NUM = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
NUM_RE = re.compile(
    rf"(?:US\$|Rs\.?\s*|~)?\b(?:{BIG_NUM}(?![\d,]*(?:\.\d)?(?:st|nd|rd|th)\b)(?:\s*(?:million|billion))?(?:\s*{UNITS})?|{WORD_NUM}\s+{UNITS})",
    re.I,
)
CAP = r"[A-Z][\w'’\-]*\.?"
PROPER_RE = re.compile(rf"(?:{CAP})(?:\s+(?:(?:of|de|the|and)\s+(?={CAP}))?(?:{CAP}|[IVX]+\b|\d+(?:st|nd|rd|th)\b))*")
NOT_NAMES = {
    "the", "a", "an", "it", "he", "she", "they", "this", "that", "these", "those", "in", "on", "at", "as", "after",
    "before", "during", "since", "from", "by", "sri", "lanka", "sri lanka", "sri lankan", "ceylon", "no", "yes",
    "actually", "today", "however", "although", "while", "when", "located", "known", "both", "there", "its", "their",
    "traditionally", "following", "under", "according", "commonly", "officially", "unlike", "because", "families", "if",
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def key(text: str) -> str:
    return norm(re.sub(r"^(the|king|queen|prince|president|dr\.?)\s+", "", text.strip(), flags=re.I))


# ---------------------------------------------------------------- gazetteer
CANON: dict[str, str] = {}          # alias key -> canonical name
TYPE: dict[str, str] = {}           # canonical -> type
GROUP_OF: dict[str, list] = defaultdict(list)
_ALIASES: list[tuple[re.Pattern, str]] = []


def build_gazetteer() -> None:
    aliases = []
    for etype, spec in GROUPS:
        members = []
        for item in spec.split(";"):
            names = item.split("|")
            canon = names[0]
            members.append(canon)
            TYPE.setdefault(canon, etype)
            for n in names:
                CANON.setdefault(key(n), canon)
                aliases.append((n, canon))
        for m in members:
            GROUP_OF[m].append(members)
    for n, canon in sorted(set(aliases), key=lambda x: (-len(x[0]), x[0])):
        _ALIASES.append((re.compile(rf"(?<![\w-]){re.escape(n)}(?![\w-])", re.I), canon))


def find_names(text: str) -> list[tuple[int, int, str]]:
    """Gazetteer matches as (start, end, canonical), longest first wins, sorted by position."""
    taken: list[tuple[int, int, str]] = []
    for pat, canon in _ALIASES:
        for m in pat.finditer(text):
            if not any(m.start() < e and s < m.end() for s, e, _ in taken):
                taken.append((m.start(), m.end(), canon))
    return sorted(taken)


def canonical(name: str) -> str:
    bare = re.sub(r"\s+(?:(?:Marine )?National Park|River|Temple|Vihara(?:ya)?|Kovil)$", "", name)
    return CANON.get(key(name)) or CANON.get(key(bare), name)


# Types read from the "X is a ..." opening of an encyclopaedia overview (first hit wins).
DESCRIPTION_RULES = [
    ("species", r"species|genus|plant|tree|shrub|herb|bird|fish|frog|lizard|snake|mammal|grass|orchid|vine|fruit"),
    ("politician", r"politician|statesman|president|prime minister"),
    ("person", r"monk|writer|author|poet|actor|actress|singer|musician|cricketer|historian|scholar|physician|lawyer|activist|painter|architect"),
    ("temple", r"temple|vihara|monastery|church|mosque|kovil|shrine"),
    ("river", r"river"),
    ("place", r"town|city|village|suburb|island|lagoon|harbour|harbor"),
    ("org", r"university|organi[sz]ation|company|bank|party|agency|department|ministry|institute|authority|society"),
    ("festival", r"festival|holiday"),
    ("dish", r"dish|food|curry|sweet|beverage|drink|condiment"),
    ("art", r"dance|music|craft|art form|theatre|drama"),
]


def described_type(answer: str) -> str:
    text = re.sub(r"\([^()]*\)", "", re.sub(r"\([^()]*\([^()]*\)[^()]*\)", "", answer[:600]))
    m = re.search(r"\b(?:is|are|was|were) (?:a|an|the|one of the)\b([^.]{0,90})", text)
    if not m:
        return "other"
    hits = []
    for etype, words in DESCRIPTION_RULES:
        h = re.search(rf"\b(?:{words})s?\b", m.group(1), re.I)
        if h:
            hits.append((h.start(), etype))
    return min(hits)[1] if hits else "other"


def entity_type(entity: str, question: str = "") -> str:
    if entity in TYPE:
        return TYPE[entity]
    for etype, pat in TYPE_RULES:
        if re.search(pat, entity):
            return etype
    names = find_names(entity)
    if names and names[0][0] == 0:
        return TYPE[names[0][2]]
    if re.match(r"who\b", question, re.I):
        return "person"
    return "other"


# ------------------------------------------------------------- confuser map
def load_confuser_map() -> dict[str, list[str]]:
    """Read CONFUSER_MAP from the V5 trainer without importing it (it needs torch)."""
    tree = ast.parse((ROOT / "scripts/train_colab_v5.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "CONFUSER_MAP":
            return ast.literal_eval(node.value)
    raise RuntimeError("CONFUSER_MAP not found")


def mapped_confusers(term: str, cmap: dict) -> list[str]:
    names = {canonical(term)} | {c for _, _, c in find_names(term)}
    out = []
    for target, lures in cmap.items():
        if re.fullmatch(r"\d+", target) or canonical(target) not in names:
            continue
        for lure in lures:
            c = CANON.get(key(lure))  # only keep lures that are real, known names
            if c and c not in names:
                out.append(c)
    return out


# ------------------------------------------------------------ entity / short
def subject_entity(question: str, answer: str, titles: dict) -> str:
    q = question
    for pat, title in titles["patterns"]:
        if pat.search(q):
            return canonical(title)
    names = find_names(q)
    if names:
        return names[0][2]
    cands = [p for p in PROPER_RE.findall(q) if p.lower().strip(".") not in NOT_NAMES]
    cands = [re.sub(r"^(Who|What|When|Where|Which|Why|How|Did|Is|Was|Are|Were|Does|Do|Can|Tell|Give|Describe|Compare|Name|Explain|List)\b\s*", "", c) for c in cands]
    cands = [re.sub(r"['’]s$", "", c) for c in cands if c and c.lower().strip(".") not in NOT_NAMES]
    cands = [re.sub(r"^Sri Lanka(n|['’]s)?\s*", "", c) for c in cands]
    cands = [c for c in cands if c]
    if cands:
        return canonical(max(cands, key=len))
    names = find_names(answer[:160])
    if names:
        return names[0][2]
    m = re.search(r"Sri Lanka(?:['’]s|n)?\s+([a-z][a-z\- ]{3,40}?)(?:\?|$| and | in )", q)
    return f"Sri Lankan {m.group(1).strip()}" if m else "Sri Lanka"


def limit(text: str) -> str:
    text = text.strip(" .,;:\"'()")
    return text if 0 < len(text.split()) <= 8 else ""


def short_from_qa(question: str, answer: str) -> str:
    q, a = question.strip(), answer.strip()
    ql = q.lower()
    yn = re.match(r"(yes|no)\b[.,]", a, re.I)
    if re.match(r"(is|are|was|were|did|does|do|has|have|had|can|could|will|would)\b", ql):
        return yn.group(1).capitalize() if yn else ""
    if yn:
        return ""
    if re.match(r"(describe|compare|explain|tell me|give|how did|how do|how does|how is|how was|how were|how are|why|what (were|was) the (major|main|role|significance|impact)|what happened|what role)", ql):
        return ""
    if re.search(r"\band (what|why|how|which|who|when|where|is|are|was|were|did|does|do|end)\b", ql):
        return ""
    first = re.split(r"(?<=[a-z0-9\)])\.\s+(?=[A-Z])", a)[0]
    if re.match(r"(when|in (what|which) year|what year|on what date|which year)\b", ql):
        if re.search(r"\b(serve[ds]?|reign|in office|was .*(president|prime minister))\b", ql):
            return ""  # a term has two ends; one date would be half an answer
        m = DATE_RE.search(first)
        return m.group(0) if m else ""
    if re.match(r"how (many|much|tall|long|high|large|big|old)\b", ql):
        m = NUM_RE.search(first)
        return limit(m.group(0)) if m else ""
    if not re.match(r"(who|whom|which|what|where|name|in which|in what|under which|at which|on which)\b", ql):
        return ""
    qn = norm(q)

    def fresh(c: str) -> bool:
        n = norm(c)
        return bool(n) and n not in qn and n not in NOT_NAMES and len(c) > 1

    m = re.search(rf"\b(?:is|are|was|were) (?:called|known as|named)\s+(?:the\s+)?({PROPER_RE.pattern})", first)
    m2 = re.search(r"\b(?:is called|known as)\s+([a-z][\w\-]+(?: [a-z][\w\-]+)?)\b", first)
    if re.search(r"\bprovince\b", ql) and ql.startswith(("which", "in which", "what")):
        for _, _, c in find_names(first):
            if TYPE[c] == "province" and fresh(c):
                return c
    cap = re.search(r"capital (?:city )?(?:is|of [^.]{0,40}? is)\s+([A-Z][\w\-]+(?: [A-Z][\w\-]+){0,3})", first)
    if "capital" in ql and cap and fresh(cap.group(1)):
        return limit(cap.group(1))
    lead = re.match(rf"(?:The\s+)?({PROPER_RE.pattern})", first)
    if lead:
        c = re.sub(r"^The\s+", "", lead.group(1))
        after = first[lead.end():]
        # A leading name is the answer only when the sentence goes on to state something about it.
        if (fresh(c) and c.split()[0].lower() not in NOT_NAMES and not re.match(r"['’]s\b", after)
                and re.match(r"\s*($|[,.(;:—–]|(?:is|was|are|were|of|wrote|built|won|served|became|led|founded|composed|designed|constructed|commissioned|introduced|holds|remains)\b)", after)):
            return limit(c)
    if m and fresh(m.group(1)):
        return limit(m.group(1))
    if m2 and fresh(m2.group(1)) and "call" in ql:
        return limit(m2.group(1))
    # Otherwise accept a single unambiguous gazetteer name from the first sentence.
    hits = []
    for _, _, c in find_names(first):
        if fresh(c) and c not in hits:
            hits.append(c)
    if len(hits) == 1 and re.match(r"(who|which)\b", ql):
        return hits[0]
    return ""


def short_from_value(value: str) -> str:
    v = re.sub(r"\s*\([^)]*\)", "", value).strip()
    if limit(v):
        return limit(v)
    return limit(re.split(r"[;,]| — ", v)[0])


# ------------------------------------------------------------------- sources
def rec(pillar, entity, question, answer, short, source):
    return {"pillar": pillar, "entity": entity, "question": clean(question), "answer": clean(answer),
            "short_answer": short, "source": source}


def card_records():
    templates = {
        "location": "Where is {e} located?", "district": "Which district is {e} in?",
        "province": "Which province is {e} in?", "capital": "What is the capital of {e}?",
        "height": "How tall is {e}?", "elevation": "What is the elevation of {e}?", "length": "How long is {e}?",
        "builder": "Who built {e}?", "builders": "Who built {e}?", "author": "Which author is associated with {e}?",
        "opened": "When was {e} opened?", "completed": "When was {e} completed?",
        "established": "When was {e} established?", "unesco year": "In which year did UNESCO inscribe {e}?",
        "date": "What is the date of {e}?", "founder": "Who founded {e}?", "months": "In which months does {e} take place?",
        "origin": "Where did {e} originate?", "reign": "When was the reign of {e}?", "deity": "Which deity is honoured at {e}?",
        "ingredients": "What are the ingredients of {e}?", "core ingredients": "What are the core ingredients of {e}?",
    }
    for i, (pillar, name, _tag, summary, lead, facts, _note) in enumerate(V5_ENTITY_CARDS):
        short_name = re.sub(r"\s*\([^)]*\)", "", name).strip()
        ent = canonical(short_name)
        src = f"scripts/v5_knowledge_expansion.py#V5_ENTITY_CARDS[{i}]"
        yield rec(pillar, ent, f"What is {short_name}?", f"{short_name} is {summary}.", "", src + ":summary")
        lead = lead.strip()
        if not re.search(r" (vs|and) |&", short_name) and re.search(r"\b(is|is called|is the|are|are called)$", lead):
            yield rec(pillar, ent, f"{lead} what?", f"{lead} {short_name}.", limit(short_name), src + ":reverse_lead")
        for part in facts.split(";"):
            if ":" not in part:
                continue
            k, v = (x.strip() for x in part.split(":", 1))
            kl = k.lower()
            if norm(v) and norm(re.sub(r"\([^)]*\)", "", v)) in norm(name):
                continue  # "Park: Yala National Park" only restates the entity
            # Some cards use a name or year as the key; that name is then the subject.
            named = key(k) in CANON or re.match(r"[A-Z][\w'.]* [A-Z]", k)
            if named or re.match(r"\d", k):
                subject = canonical(re.sub(r"\s*\([^)]*\)", "", k).strip()) if named else ent
                q = f"In the context of {short_name}, what is notable about {k}?"
                a = f"{k}: {v}."
            else:
                subject = ent
                q = templates.get(kl, "What is the {k} of {e}?").format(e=short_name, k=kl)
                a = f"{short_name} — {k}: {v}."
            yield rec(pillar, subject, q, a, short_from_value(v), f"{src}:{k}")


def wiki_titles(rows: list[dict]) -> dict:
    titles = {}
    for r in rows:
        if r["id"].startswith("wiki"):
            slug = r["id"].split("__")[-2]
            rx = r"[\W_]+".join(re.escape(p) if p.isascii() else r"\w+" for p in slug.split("_") if p)
            m = re.search(rf"(?<!\w){rx}(?!\w)", r["messages"][1]["content"], re.I)
            if m:
                titles[r["id"]] = m.group(0)
    return titles


def collect() -> list[dict]:
    master = load_jsonl(ROOT / MASTER)
    politics = load_jsonl(ROOT / POLITICS)
    by_id = wiki_titles(master)
    # Titles of two or more words are specific enough to recognise inside gold questions.
    names = sorted({t for t in by_id.values() if len(t.split()) >= 2}, key=lambda t: (-len(t), t))
    titles = {"patterns": [(re.compile(rf"(?<!\w){re.escape(t)}(?!\w)", re.I), t) for t in names]}
    none = {"patterns": []}
    out = []

    def qa(pillar, q, a, source, entity=None):
        gaz = find_names(q)
        ent = entity or (gaz[0][2] if gaz else subject_entity(q, a, titles if pillar != POL else none))
        out.append(rec(pillar, ent, q, a, "" if source.startswith(MASTER + "#wiki") else short_from_qa(q, a), source))

    for i, (q, a, pillar) in enumerate(CURATED_QA_BANK):
        qa(pillar, q, a, f"scripts/curated_knowledge_bank.py#CURATED_QA_BANK[{i}]")
    for i, (q, a, pillar) in enumerate(V5_GOLD_QA):
        qa(pillar, q, a, f"scripts/v5_knowledge_expansion.py#V5_GOLD_QA[{i}]")
    out.extend(card_records())
    for i, r in enumerate(politics):
        msgs = {m["role"]: m["content"] for m in r["messages"]}
        qa(POL, msgs["user"], msgs["assistant"], f"{POLITICS}#{i}")
    for r in master:
        users = [m["content"] for m in r["messages"] if m["role"] == "user"]
        bots = [m["content"] for m in r["messages"] if m["role"] == "assistant"]
        for turn, (q, a) in enumerate(zip(users, bots)):
            title = by_id.get(r["id"])
            src = f"{MASTER}#{r['id']}" + (f":{turn}" if turn else "")
            qa(r["pillar"], q, a, src, canonical(title) if title else None)
    return out


# --------------------------------------------------------------------- dedupe
def dedupe(rows: list[dict]) -> list[dict]:
    kept: list = []
    seen_short: dict = {}
    by_entity: dict = defaultdict(list)
    seen_q: dict = {}
    for r in rows:
        ek, q, s = key(r["entity"]), norm(r["question"]), norm(r["short_answer"])
        dup = seen_q.get(q)
        if dup is None and s and s not in ("yes", "no"):
            j = seen_short.get((ek, s))
            # Same subject and value can still be a different fact; the wording must overlap too.
            if j is not None and difflib.SequenceMatcher(None, q, norm(kept[j]["question"])).ratio() >= 0.5:
                dup = j
        if dup is None:
            nums = re.findall(r"\d+", q)
            for j in by_entity[ek]:
                o = kept[j]
                oq, os_ = norm(o["question"]), norm(o["short_answer"])
                # Templated questions look alike; never merge ones with different numbers or answers.
                if re.findall(r"\d+", oq) != nums or (s and os_ and s != os_):
                    continue
                if difflib.SequenceMatcher(None, q, oq).ratio() >= 0.9:
                    dup = j
                    break
        if dup is None:
            dup = len(kept)
            kept.append(r)
            by_entity[ek].append(dup)
        elif len(r["answer"]) > len(kept[dup]["answer"]):
            r = dict(r, short_answer=r["short_answer"] or kept[dup]["short_answer"])
            kept[dup] = r
        seen_q.setdefault(q, dup)
        if s:
            seen_short.setdefault((ek, s), dup)
    return kept


def add_confusers(rows: list[dict], cmap: dict) -> None:
    real = {r["entity"] for r in rows if "#wiki" in r["source"] or "#V5_ENTITY_CARDS" in r["source"]}
    pool: dict = defaultdict(set)
    for r in rows:
        if r["entity"] in real and r["entity"] != "Sri Lanka" and not re.search(r" vs |&|:", r["entity"]):
            pool[(r["entity_type"], r["pillar"])].add(r["entity"])
    for r in rows:
        # Confuse the answer when it is a known name (that is what gets swapped), else the subject.
        short = r["short_answer"]
        names = find_names(short)
        term = names[0][2] if names and names[0][0] <= 6 else r["entity"]  # allow "The "/"King "
        banned = norm(f"{r['entity']} {short} {term}")
        own = {term, r["entity"], canonical(short)} | {c for _, _, c in names}
        cands = mapped_confusers(term, cmap)
        for members in GROUP_OF.get(term, []):
            i, n = members.index(term), len(members)
            for step in range(1, n):  # nearest neighbours first: +1, -1, +2, -2 ...
                for j in (i + step, i - step):
                    if 0 <= j < n:
                        cands.append(members[j])
        etype = TYPE.get(term) or (r["entity_type"] if term == r["entity"] else entity_type(term))
        if not GROUP_OF.get(term) and etype not in NO_FALLBACK_TYPES:
            same = pool.get((etype, r["pillar"]), set())
            cands += sorted(same, key=lambda x: (-difflib.SequenceMatcher(None, x.lower(), term.lower()).ratio(), x))
        out = []
        for c in cands:
            nc = norm(c)
            if c in own or c in out or not nc or nc in banned:
                continue
            out.append(c)
            if len(out) == 4:
                break
        r["confusers"] = out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    build_gazetteer()
    rows = collect()
    print(f"collected: {len(rows)}")
    rows = dedupe(rows)
    print(f"after dedupe: {len(rows)}")

    held = [r["question"] for p in HELD_OUT if p.exists() for r in load_jsonl(p) if r.get("question")]
    norms = {norm(q) for q in held}
    toks = [content_tokens(q) for q in held]
    before = len(rows)
    rows = [r for r in rows if not is_leaked(r["question"], norms, toks)]
    print(f"leak drops: {before - len(rows)} (against {len(held)} held-out questions)")

    for r in rows:
        r["entity_type"] = entity_type(r["entity"], r["question"])
    # One type per entity: fill "other" from the entity's encyclopaedia description.
    described: dict = {}
    for r in rows:
        if "#wiki_ov" in r["source"] and r["entity_type"] == "other":
            described.setdefault(r["entity"], described_type(r["answer"]))
    for r in rows:
        if r["entity_type"] == "other":
            r["entity_type"] = described.get(r["entity"], "other")
    add_confusers(rows, load_confuser_map())

    fields = ("pillar", "entity", "entity_type", "question", "answer", "short_answer", "source", "confusers")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(rows, 1):
            f.write(json.dumps({"id": f"fact__{i:05d}", **{k: r[k] for k in fields}}, ensure_ascii=False) + "\n")

    print(f"\ntotal facts: {len(rows)} -> {OUT.relative_to(ROOT)}")
    for label in ("pillar", "entity_type"):
        print(f"\nby {label}:")
        for k, n in sorted(Counter(r[label] for r in rows).items(), key=lambda x: (-x[1], x[0])):
            print(f"  {k:32s} {n}")
    wiki = sum(r["source"].startswith(MASTER + "#wiki") for r in rows)
    empty = sum(not r["short_answer"] for r in rows)
    print(f"\nwiki rows: {wiki} (short_answer left empty by design)")
    print(f"empty short_answer: {empty} (of which non-wiki: {empty - wiki})")
    print(f"fewer than 2 confusers: {sum(len(r['confusers']) < 2 for r in rows)}")
    counts = Counter(r["entity"] for r in rows)
    thin = sorted(e for e, n in counts.items() if n == 1)
    print(f"\nentities: {len(counts)}, with only 1 fact: {len(thin)}")
    print("  " + "; ".join(thin))


if __name__ == "__main__":
    main()
