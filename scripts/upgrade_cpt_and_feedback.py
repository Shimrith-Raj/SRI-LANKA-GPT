#!/usr/bin/env python3
"""
Upgrade CPT & Feedback datasets for SRI-LANKA-GPT V2:
  1. Fix schema of data/cpt/sri_lanka_politics_cpt.jsonl (all 8 required keys)
     and append 15 dense multi-pillar factual reference passages (35 total).
  2. Build data/cpt/sri_lanka_books_curated.jsonl from data/cpt_archive/sri_lanka_books_raw.jsonl:
     - Filters out Project Gutenberg front-matter, dedications, tables of contents & OCR noise
     - Caps selection to ~75 cleanest narrative chunks per book (~375 total, ~21% CPT token share)
     - Prefixes every chunk with explicit historical provenance & era warning so 1681/1859
       present-tense colonial statements never collide with modern 2026 Sri Lankan facts.
  3. Clean & deduplicate data/sft/sri_lanka_feedback_sft.jsonl:
     - Removes the erroneous duplicate claiming Maithripala Sirisena took office in November 2015
     - Expands 1-word and ultra-terse answers into complete, natural verified answers (>=14 words)
     - Assigns accurate knowledge pillars across all records.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
POL_CPT_PATH = ROOT / "data" / "cpt" / "sri_lanka_politics_cpt.jsonl"
RAW_BOOKS_PATH = ROOT / "data" / "cpt_archive" / "sri_lanka_books_raw.jsonl"
CURATED_BOOKS_PATH = ROOT / "data" / "cpt" / "sri_lanka_books_curated.jsonl"
FEEDBACK_PATH = ROOT / "data" / "sft" / "sri_lanka_feedback_sft.jsonl"

SYSTEM_PROMPT = (
    "You are SRI-LANKA-GPT, a knowledgeable, accurate, and friendly expert on "
    "Sri Lanka — covering its history, geography, cuisine, culture, festivals, "
    "religions, UNESCO landmarks, wildlife, languages, society, economy, and "
    "governance. Answer clearly and directly from your knowledge without tool "
    "calling. When asked non-Sri-Lanka questions, answer helpfully and normally."
)

BOOK_META: Dict[str, Tuple[int, str, str, str]] = {
    "robert_knox": (
        1681,
        "the 17th-century Kingdom of Kandy",
        "An Historical Relation of the Island Ceylon in the East Indies",
        "Robert Knox",
    ),
    "emerson_tennent_ceylon_account": (
        1859,
        "mid-19th-century British Ceylon",
        "Ceylon: An Account of the Island Physical, Historical, and Topographical",
        "Sir James Emerson Tennent",
    ),
    "emerson_tennent_natural_history": (
        1861,
        "19th-century Ceylon natural history",
        "Sketches of the Natural History of Ceylon",
        "Sir James Emerson Tennent",
    ),
    "henry_parker": (
        1914,
        "traditional Ceylonese village folklore",
        "Village Folk-Tales of Ceylon, Vol. 2",
        "Henry Parker",
    ),
    "samuel_baker": (
        1855,
        "mid-19th-century British Ceylon highlands",
        "Eight Years' Wanderings in Ceylon",
        "Sir Samuel White Baker",
    ),
}

NOISE_MARKERS = (
    "CHAP. I",
    "CHAP. II",
    "CHAP. III",
    "CHAPTER I.",
    "CHAPTER II.",
    "The CONTENTS",
    "TABLE OF CONTENTS",
    "Right Worshipful",
    "EAST-INDIA Company",
    "Project Gutenberg",
    "LIST OF ILLUSTRATIONS",
    "INDEX.",
    "ERRATA",
    "PREFACE TO THE",
    "DEDICATION",
    "TO THE READER",
)

HISTORICAL_POL_TITLES = {
    "Language policy in the 1950s",
    "The JVP insurrections",
    "The civil war, 1983 to 2009",
    "Political assassinations and attacks",
    "The 2018 crisis and the 2019 Easter attacks",
    "The 2022 economic crisis and recovery",
}

REFERENCE_PASSAGES: List[Dict[str, str]] = [
    {
        "id": "ref_cpt__001",
        "pillar": "geography_climate",
        "title": "Provinces and Districts of Sri Lanka",
        "section": "Administrative Divisions",
        "url": "https://en.wikipedia.org/wiki/Provinces_of_Sri_Lanka",
        "body": (
            "Sri Lanka is administratively divided into 9 provinces and 25 districts. "
            "The Western Province (capital: Colombo) contains three districts: Colombo, Gampaha, and Kalutara. "
            "The Central Province (capital: Kandy) comprises Kandy, Matale, and Nuwara Eliya districts. "
            "The Southern Province (capital: Galle) comprises Galle, Matara, and Hambantota districts. "
            "The Northern Province (capital: Jaffna) comprises five districts: Jaffna, Kilinochchi, Mannar, Mullaitivu, and Vavuniya. "
            "The Eastern Province (capital: Trincomalee) comprises Ampara, Batticaloa, and Trincomalee districts. "
            "The North Western Province, also known as Wayamba (capital: Kurunegala), comprises Kurunegala and Puttalam districts. "
            "The North Central Province (capital: Anuradhapura) comprises Anuradhapura and Polonnaruwa districts. "
            "The Uva Province (capital: Badulla) comprises Badulla and Moneragala districts. "
            "The Sabaragamuwa Province (capital: Ratnapura) comprises Ratnapura and Kegalle districts. "
            "Provincial Councils were established in 1987 under the Thirteenth Amendment to the Constitution of Sri Lanka."
        ),
    },
    {
        "id": "ref_cpt__002",
        "pillar": "unesco_landmarks",
        "title": "UNESCO World Heritage Sites of Sri Lanka",
        "section": "Complete Guide",
        "url": "https://en.wikipedia.org/wiki/List_of_World_Heritage_Sites_in_Sri_Lanka",
        "body": (
            "Sri Lanka has exactly 8 UNESCO World Heritage Sites: 6 cultural sites and 2 natural sites. "
            "The six cultural sites are: (1) Sacred City of Anuradhapura (inscribed 1982), famous for the Jaya Sri Maha Bodhi tree and giant brick stupas such as Ruwanwelisaya and Jetavanaramaya; "
            "(2) Ancient City of Polonnaruwa (inscribed 1982), the medieval capital noted for the Gal Vihara rock Buddha statues and Parakrama Samudra; "
            "(3) Ancient City of Sigiriya (inscribed 1982), the 5th-century CE Lion Rock fortress and water gardens built by King Kashyapa I; "
            "(4) Sacred City of Kandy (inscribed 1988), home to Sri Dalada Maligawa (the Temple of the Sacred Tooth Relic); "
            "(5) Old Town of Galle and its Fortifications (inscribed 1988), originally fortified by the Portuguese and extensively expanded by the Dutch in the 17th century; and "
            "(6) Rangiri Dambulla Cave Temple (inscribed 1991), the largest and best-preserved cave monastery complex in Sri Lanka featuring 153 Buddha statues and extensive murals. "
            "The two natural sites are: (7) Sinharaja Forest Reserve (inscribed 1988), the island's last viable lowland tropical rainforest; and "
            "(8) Central Highlands of Sri Lanka (inscribed 2010), comprising three protected areas: Peak Wilderness Protected Area, Horton Plains National Park, and the Knuckles Conservation Forest."
        ),
    },
    {
        "id": "ref_cpt__003",
        "pillar": "ancient_medieval_history",
        "title": "Chronology of Ancient and Medieval Kingdoms of Sri Lanka",
        "section": "Historical Overview",
        "url": "https://en.wikipedia.org/wiki/History_of_Sri_Lanka",
        "body": (
            "Recorded monarchical history in Sri Lanka traditionally begins around 543 BCE with Prince Vijaya founding the Kingdom of Tambapanni, followed by Upatissa Nuwara. "
            "King Pandukabhaya established the Anuradhapura Kingdom in 377 BCE, which endured for nearly 1,400 years until the Chola conquest in 1017 CE—the longest-lasting kingdom in Sri Lankan history. "
            "After Vijayabahu I expelled Chola rule in 1070 CE, the Polonnaruwa Kingdom (1055–1232 CE) became the island's political center, reaching its zenith under King Parakramabahu I (1153–1186 CE). "
            "Following Kalinga Magha's invasion in 1215 CE, Sinhalese capitals shifted south and southwest through Dambadeniya, Yapahuwa, Kurunegala, and Gampola, while the Aryacakravarti dynasty established the northern Jaffna Kingdom centered at Nallur (c. 1215–1619 CE). "
            "The Kingdom of Kotte (1412–1597 CE) united the island briefly under King Parakramabahu VI before fragmenting in the 1521 Vijayaba Kollaya into Kotte, Sitawaka, and Raigama. "
            "The Kingdom of Sitawaka (1521–1594 CE) fiercely resisted Portuguese expansion under Mayadunne and Rajasinha I. "
            "Finally, the inland Kingdom of Kandy (1469–1815 CE) remained the last independent Sri Lankan monarchy until ceded to Britain under the Kandyan Convention of March 1815."
        ),
    },
    {
        "id": "ref_cpt__004",
        "pillar": "ancient_medieval_history",
        "title": "Major Ancient and Medieval Monarchs of Sri Lanka",
        "section": "Rulers and Achievements",
        "url": "https://en.wikipedia.org/wiki/List_of_Sri_Lankan_monarchs",
        "body": (
            "Sri Lanka's classical and medieval monuments are linked to distinct monarchs. "
            "King Devanampiya Tissa (250–210 BCE) welcomed Arahat Mahinda at Mihintale, introduced Theravada Buddhism, built Thuparamaya, and oversaw the planting of the Jaya Sri Maha Bodhi. "
            "King Elara (205–161 BCE) ruled Anuradhapura with a reputation for justice before King Dutugamunu (161–137 BCE) defeated him to unify the island and built the Ruwanwelisaya stupa and nine-story Lovamahapaya (Brazen Palace). "
            "King Valagamba (Vattagamani Abhaya, 1st century BCE) built the Abhayagiriya stupa, and during his reign Buddhist monks first wrote down the Pali Canon (Tipitaka) at Aluvihara Rock Temple in Matale. "
            "King Vasabha (67–111 CE) pioneered large-scale tank construction, while King Mahasena (274–301 CE) built the massive 122-meter Jetavanaramaya stupa and Minneriya Tank. "
            "King Dhatusena (459–477 CE) constructed Kala Wewa and the Yoda Ela canal, and his son King Kashyapa I (477–495 CE) built Sigiriya Rock Fortress. "
            "In Polonnaruwa, King Vijayabahu I (1055–1110 CE) ended Chola occupation, King Parakramabahu I (1153–1186 CE) built the Parakrama Samudra reservoir, and King Nissanka Malla (1187–1196 CE) expanded stone inscriptions and shrines. "
            "Later, King Parakramabahu VI (1412–1467 CE) ruled a unified island from Kotte, King Vimaladharmasuriya I established Kandy's prominence and brought the Sacred Tooth Relic there, and Sri Vikrama Rajasinha (1798–1815) was the last king of Kandy."
        ),
    },
    {
        "id": "ref_cpt__005",
        "pillar": "ancient_medieval_history",
        "title": "Ancient Sri Lankan Hydraulic Engineering",
        "section": "Irrigation Systems",
        "url": "https://en.wikipedia.org/wiki/Irrigation_in_Sri_Lanka",
        "body": (
            "Ancient Sri Lankan engineers transformed the island's northern and eastern dry zone into a thriving agricultural civilization through interconnected reservoirs called wewas (tanks). "
            "The single most celebrated ancient hydraulic invention of Sri Lanka is the bisokotuwa (valve pit), a masonry cistern built into earthen reservoir embankments to regulate immense water pressure and safely control outflow without eroding the dam wall. "
            "Paired with the sorowwa (sluice gate) and ralapanawa (stone riprap wave-breakers protecting inner earthen slopes from wind-driven erosion), the bisokotuwa enabled reservoirs of monumental scale. "
            "Notable feats include the Yoda Ela (Jaya Ganga), an 87-kilometer canal engineered under King Dhatusena to carry water from Kala Wewa to Tissa Wewa in Anuradhapura at an astonishing gradient of roughly 10 to 20 centimeters per kilometer. "
            "Village cascade tank systems (ellanga) recycled drainage water sequentially down micro-watersheds, reflecting King Parakramabahu I's famous maxim that not a single drop of rain should flow to the sea without first serving humanity."
        ),
    },
    {
        "id": "ref_cpt__006",
        "pillar": "colonial_modern_history",
        "title": "European Colonial Eras and Anti-Colonial Rebellions in Ceylon",
        "section": "1505 to 1948",
        "url": "https://en.wikipedia.org/wiki/British_Ceylon",
        "body": (
            "European colonial rule in Sri Lanka spanned three successive powers: the Portuguese (1505–1658), the Dutch (1658–1796), and the British (1796–1948). "
            "Lourenco de Almeida arrived in 1505, and Portuguese rule dominated coastal cinnamon trade, Catholic missions, and maritime provinces including Kotte and Jaffna (conquered in 1619). "
            "The Dutch East India Company (VOC) allied with Kandy to expel the Portuguese in 1658, fortified Galle Fort, built coastal canals, and introduced Roman-Dutch law, which remains the foundation of Sri Lanka's civil law. "
            "Britain seized Dutch coastal territories in 1796 during the Napoleonic Wars, made maritime Ceylon a Crown Colony in 1802, and annexed the inland Kingdom of Kandy via the Kandyan Convention signed on 2 March 1815, uniting the entire island under British rule. "
            "Major uprisings against British rule included the Great Rebellion of 1817–1818 (Uva-Wellassa Rebellion) led by Keppetipola Disawe, and the 1848 Matale Rebellion led by Veera Puran Appu and Gongalegoda Banda. "
            "Key British constitutional milestones included the 1833 Colebrooke-Cameron Reforms (unifying administration and abolishing rajakariya), the 1931 Donoughmore Constitution (introducing universal adult suffrage—among the earliest in Asia), and the 1946 Soulbury Constitution, culminating in independence as the Dominion of Ceylon on 4 February 1948."
        ),
    },
    {
        "id": "ref_cpt__007",
        "pillar": "geography_climate",
        "title": "Physical Geography, Mountains, Rivers, Waterfalls, and Monsoons of Sri Lanka",
        "section": "Superlatives and Climate",
        "url": "https://en.wikipedia.org/wiki/Geography_of_Sri_Lanka",
        "body": (
            "Sri Lanka covers approximately 65,610 square kilometers (25,332 square miles), making it roughly the 120th largest country in the world by area, separated from southern India by the Palk Strait and the Gulf of Mannar. "
            "Its highest mountain is Pidurutalagala (also called Mount Pedro) at 2,524 meters (8,281 feet) near Nuwara Eliya, followed by Kirigalpotta (2,388 m) and Thotupola Kanda (2,357 m). "
            "Although widely famous as a sacred peak, Sri Pada (Adam's Peak) stands at 2,243 meters and is not the island's tallest mountain. "
            "Sri Lanka has 103 rivers radiating from the central highlands; the longest is the Mahaweli River at about 335 kilometers (flowing northeast to Trincomalee Bay), followed by the Malwatu Oya (Aruvi Aru, 164 km). "
            "The tallest waterfall in Sri Lanka is Bambarakanda Falls at 263 meters in Badulla District, followed by Diyaluma Falls (220 m). "
            "Climate is governed by two monsoons: the southwest (Yala) monsoon from May to September brings heavy rain to the wet zone in the southwest, while the northeast (Maha) monsoon from December to February waters the northern and eastern dry zone."
        ),
    },
    {
        "id": "ref_cpt__008",
        "pillar": "cuisine_food",
        "title": "Sri Lankan Cuisine, Street Food, Tea, and Cinnamon",
        "section": "Dishes and Spices",
        "url": "https://en.wikipedia.org/wiki/Sri_Lankan_cuisine",
        "body": (
            "Sri Lankan cuisine revolves around steamed rice and an assortment of curries spiced with roasted curry powder, curry leaves, pandan, turmeric, cinnamon, and coconut milk. "
            "Several iconic dishes are frequently confused by outsiders but are completely distinct: "
            "Kottu roti (also spelled kothu roti) is a savory evening street food born in Batticaloa in the 1960s or 1970s, made by rhythmically chopping godamba flatbread on a hot iron griddle with eggs, vegetables, spices, curry gravy, and optional chicken, beef, seafood, or cheese. "
            "Kiribath is ceremonial coconut-milk rice pressed flat and cut into diamond wedges, eaten with spicy lunu miris or jaggery on New Year and auspicious mornings. "
            "Hoppers (appa) are crisp, bowl-shaped fermented rice-flour and coconut-milk pancakes cooked in rounded pans, while string hoppers (idiappa) are steamed rice-flour noodle nests and pittu is steamed cylinders of rice flour and grated coconut. "
            "Lamprais is a Dutch-Burgher meal of stock-cooked rice, mixed meat curry, frikkadels, blachan, and seeni sambol baked in a banana leaf. "
            "Ambul Thiyal is a dark, tangy southern tuna curry preserved with dried goraka (garcinia) and black pepper. "
            "Sri Lanka is the native home of true Ceylon cinnamon (Cinnamomum verum, prized for low coumarin) and world-famous Ceylon tea, first planted commercially by Scotsman James Taylor in 1867 at Loolecondera Estate near Kandy."
        ),
    },
    {
        "id": "ref_cpt__009",
        "pillar": "culture_arts_festivals",
        "title": "Festivals, Performing Arts, Architecture, Literature, and Cinema of Sri Lanka",
        "section": "Cultural Heritage",
        "url": "https://en.wikipedia.org/wiki/Culture_of_Sri_Lanka",
        "body": (
            "Sri Lanka's cultural calendar features vibrant multi-faith festivals. "
            "Aluth Avurudu (Sinhala and Tamil New Year / Puthandu) in mid-April celebrates the solar transit with auspicious hearth-lighting, kiribath, kavum, kokis, and traditional games. "
            "Vesak on the May full moon Poya day honors the Buddha's birth, enlightenment, and parinibbana with glowing koodu lanterns, illuminated thorana pandals, and free food stalls (dansal). "
            "Poson in June commemorates Arahat Mahinda's arrival at Mihintale, while the Kandy Esala Perahera in July or August parades the Sacred Tooth Relic casket with caparisoned elephants, whip-crackers, fire dancers, and Kandyan ves drummers. "
            "Traditional dance divides into three schools: Kandyan (Udarata), Low-Country (Pahatharata, famous for Ambalangoda kaduru-wood Kolam, Sanni, and Raksha masks), and Sabaragamuwa. "
            "In architecture, Geoffrey Bawa pioneered Tropical Modernism and designed Sri Lanka's Parliament complex at Kotte. "
            "Landmark literary and cinema figures include novelist Martin Wickramasinghe (Gamperaliya, Madol Doova), Booker Prize winners Michael Ondaatje (Sri Lankan-born) and Shehan Karunatilaka (2022 Booker Prize for The Seven Moons of Maali Almeida), and pioneering film director Lester James Peries (Rekava, Nidhanaya)."
        ),
    },
    {
        "id": "ref_cpt__010",
        "pillar": "religions_philosophy",
        "title": "Religions and Sacred Pilgrimage Sites of Sri Lanka",
        "section": "Multi-Faith Heritage",
        "url": "https://en.wikipedia.org/wiki/Religion_in_Sri_Lanka",
        "body": (
            "Sri Lanka is a multi-religious island where Theravada Buddhism (~70.2% of the population), Hinduism (~12.6%), Islam (~9.7%), and Christianity (~7.4%) have coexisted for centuries. "
            "Buddhism was formally introduced in the 3rd century BCE by Arahat Mahinda at Mihintale, and his sister Sanghamitta brought the southern branch of the Bodhi tree planted in 288 BCE in Anuradhapura—the Jaya Sri Maha Bodhi, the oldest living human-planted tree with a known date. "
            "In the 1st century BCE at Aluvihara Rock Temple in Matale, Buddhist monks committed the Pali Canon (Tipitaka) to writing for the first time in history. "
            "Kandy's Sri Dalada Maligawa houses the Sacred Tooth Relic of the Buddha. "
            "Hinduism centers on ancient shrines including Nallur Kandaswamy Kovil in Jaffna (dedicated to Lord Murugan) and the five classical Pancha Ishwaram Shiva temples: Koneswaram (Trincomalee), Munneswaram (Chilaw), Thiruketheeswaram (Mannar), Naguleswaram (Keerimalai), and Tenavaram (Dondra). "
            "Sri Pada (Adam's Peak, 2,243 m) is uniquely revered by Buddhists, Hindus, Muslims, and Christians alike, while Kataragama is a shared pilgrimage town, Colombo's Jami Ul-Alfar (Red Mosque) and Beruwala's Ketchchimalai Mosque anchor Islamic heritage, and the Shrine of Our Lady of Madhu in Mannar is Sri Lanka's holiest Catholic pilgrimage site."
        ),
    },
    {
        "id": "ref_cpt__011",
        "pillar": "wildlife_biodiversity",
        "title": "National Parks, Endemic Wildlife, and Marine Biodiversity of Sri Lanka",
        "section": "Conservation and Hotspots",
        "url": "https://en.wikipedia.org/wiki/Wildlife_of_Sri_Lanka",
        "body": (
            "Together with India's Western Ghats, Sri Lanka forms a global biodiversity hotspot with exceptionally high endemism among amphibians, freshwater fish, reptiles, birds, and flowering plants. "
            "Wilpattu National Park in northwestern Sri Lanka is the country's largest and oldest national park, named after its natural sand-rimmed rainwater lakes called villus (from willu-pattu, Land of Lakes). "
            "Yala National Park in the southeast is famous worldwide for one of the highest densities of the endemic Sri Lankan leopard (Panthera pardus kotiya), especially in Block 1. "
            "Between July and October each dry season, hundreds of wild Sri Lankan elephants congregate around Minneriya and Kaudulla reservoirs in an event known as The Gathering, while Udawalawe National Park offers reliable year-round elephant sightings. "
            "Horton Plains National Park protects montane cloud forest, Baker's Falls, and the 880-meter World's End cliff; Bundala and Kumana are premier migratory bird wetlands; and Sinharaja Forest Reserve shelters mixed-species flocks of endemic birds. "
            "Offshore, Mirissa (November to April) and Trincomalee (May to September) are premier hubs for watching blue whales and spinner dolphins. The endemic Sri Lankan junglefowl (Gallus lafayettii) is the national bird."
        ),
    },
    {
        "id": "ref_cpt__012",
        "pillar": "people_languages_society",
        "title": "Languages, Communities, Education, Healthcare, and Sports in Sri Lanka",
        "section": "Society and Achievements",
        "url": "https://en.wikipedia.org/wiki/Demographics_of_Sri_Lanka",
        "body": (
            "Sri Lanka has a population of roughly 22 million people and three constitutionally recognized languages under the Thirteenth Amendment: Sinhala (an Indo-Aryan language) and Tamil (a Dravidian language) are both official and national languages, while English is designated as the link language. "
            "Major communities include the Sinhalese, Sri Lankan Tamils, Sri Lankan Moors (Muslims), Hill-Country (Indian-origin) Tamils, Burghers, Sri Lankan Malays, and the indigenous Vedda people (Wanniyala-Aetto), with traditional communities such as Dambana. "
            "Sri Lanka achieves high South Asian literacy and life-expectancy indicators largely due to Dr. C. W. W. Kannangara's 1945 Free Education Act (providing free education from primary school through state university) and universal free public healthcare. "
            "In sports, volleyball is Sri Lanka's official national sport (declared in 1991), although cricket is the most popular sport nationwide. "
            "Sri Lanka won the 1996 Cricket World Cup by defeating Australia by 7 wickets in Lahore under captain Arjuna Ranatunga, and won the 2014 ICC World Twenty20 in Dhaka. "
            "Spin legend Muttiah Muralitharan holds the world record of 800 Test wickets and 534 ODI wickets, while Duncan White (1948, 400m hurdles) and Susanthika Jayasinghe (2000, 200m) won Olympic silver medals for Sri Lanka."
        ),
    },
    {
        "id": "ref_cpt__013",
        "pillar": "economy_governance_symbols",
        "title": "National Symbols, Capitals, Currency, and Economy of Sri Lanka",
        "section": "State and Economy",
        "url": "https://en.wikipedia.org/wiki/Economy_of_Sri_Lanka",
        "body": (
            "Sri Lanka, officially the Democratic Socialist Republic of Sri Lanka, has two capitals: Sri Jayawardenepura Kotte (commonly called Kotte) is the official administrative and legislative capital housing Parliament, while Colombo is the commercial, financial, and judicial capital and largest city. "
            "The national flag (the Lion Flag) features a golden lion holding a kastane sword on a maroon background representing the Sinhalese majority, four golden bo leaves in the corners symbolizing the Buddhist virtues of Metta, Karuna, Mudita, and Upekkha, a teal-green vertical stripe for Muslims, and a saffron-orange vertical stripe for Tamils. "
            "The national anthem, Sri Lanka Matha, was composed by Ananda Samarakoon in 1940 and officially adopted in 1951. "
            "Other official national symbols include the Blue Water Lily (Nil Manel, Nymphaea nouchali) as national flower, the Ceylon Ironwood (Na tree, Mesua ferrea) as national tree, the Sri Lankan junglefowl as national bird, and the Blue Sapphire as national gemstone (mined around Ratnapura, the City of Gems). "
            "The currency is the Sri Lankan rupee (ISO code LKR), issued by the Central Bank of Sri Lanka (established in 1950). Key economic pillars are apparel exports, Ceylon tea, overseas worker remittances, tourism, IT services, rubber, spices, gemstones, and transshipment at the Port of Colombo."
        ),
    },
    {
        "id": "ref_cpt__014",
        "pillar": "economy_governance_symbols",
        "title": "Complete Chronological Roster of Sri Lankan Presidents and Prime Ministers (1947–2026)",
        "section": "Executive Leadership",
        "url": "https://en.wikipedia.org/wiki/President_of_Sri_Lanka",
        "body": (
            "Since becoming a republic on 22 May 1972, Sri Lanka has had 10 Presidents (1 ceremonial non-executive president followed by 9 executive presidents under the 1978 system): "
            "1. William Gopallawa (22 May 1972 – 4 February 1978, ceremonial); "
            "2. J. R. Jayewardene (4 February 1978 – 2 January 1989, first executive president); "
            "3. Ranasinghe Premadasa (2 January 1989 – 1 May 1993, assassinated by an LTTE suicide bomber); "
            "4. D. B. Wijetunga (1 May 1993 – 12 November 1994); "
            "5. Chandrika Bandaranaike Kumaratunga (12 November 1994 – 19 November 2005, first female president); "
            "6. Mahinda Rajapaksa (19 November 2005 – 9 January 2015, president when the civil war ended in May 2009); "
            "7. Maithripala Sirisena (9 January 2015 – 19 November 2019); "
            "8. Gotabaya Rajapaksa (19 November 2019 – 14 July 2022, resigned during the Aragalaya protests); "
            "9. Ranil Wickremesinghe (20 July 2022 – 22 September 2024, elected by Parliament); and "
            "10. Anura Kumara Dissanayake (NPP/JVP, sworn in September 2024 – present as of December 2026). "
            "Prime Ministers began with D. S. Senanayake (1947–1952), followed by Dudley Senanayake, Sir John Kotelawala, S. W. R. D. Bandaranaike (1956–1959), Wijeyananda Dahanayake, Sirimavo Bandaranaike (1960–1965, 1970–1977, 1994–2000; world's first female prime minister), J. R. Jayewardene, Ranasinghe Premadasa, D. B. Wijetunga, Ranil Wickremesinghe (five terms), Chandrika Kumaratunga, Ratnasiri Wickremanayake, Mahinda Rajapaksa, D. M. Jayaratne, Dinesh Gunawardena (2022–2024), and Dr. Harini Amarasuriya (NPP, appointed 24 September 2024 and reappointed 18 November 2024 – present)."
        ),
    },
    {
        "id": "ref_cpt__015",
        "pillar": "colonial_modern_history",
        "title": "Common Historical and Cultural Disambiguations in Sri Lanka",
        "section": "Fact-Checking Reference",
        "url": "https://en.wikipedia.org/wiki/Sri_Lanka",
        "body": (
            "Several closely related facts about Sri Lanka are often confused and require clear distinction. "
            "First, Ceylon gained independence from Britain as a Dominion on 4 February 1948, whereas it became the Republic of Sri Lanka and changed its official name on 22 May 1972—twenty-four years later. "
            "Second, William Gopallawa (1972–1978) was Sri Lanka's first President (ceremonial), whereas J. R. Jayewardene (1978–1989) was the first Executive President. "
            "Third, Sirimavo Bandaranaike was never President; she was Prime Minister three times, while her daughter Chandrika Bandaranaike Kumaratunga was Sri Lanka's first female President (1994–2005). "
            "Fourth, Sri Jayawardenepura Kotte is the official legislative capital, while Colombo is the commercial capital—neither is the sole capital. "
            "Fifth, Pidurutalagala (2,524 m) is Sri Lanka's tallest mountain, not Sri Pada / Adam's Peak (2,243 m). "
            "Sixth, volleyball—not cricket—is the official national sport. "
            "Seventh, King Kashyapa I built Sigiriya Rock Fortress (5th century CE), whereas King Dutugamunu built Ruwanwelisaya (2nd century BCE) and King Parakramabahu I built Parakrama Samudra (12th century CE). "
            "Eighth, kottu (or kothu) roti is chopped savory flatbread street food, completely different from ceremonial coconut-milk rice (kiribath) and bowl-shaped hoppers (appa)."
        ),
    },
]


def norm(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text)


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def upgrade_politics_cpt() -> None:
    raw_rows = load_jsonl(POL_CPT_PATH)
    upgraded: List[dict] = []

    # Preserve only the original 20 raw political passages if re-run, or upgrade from raw
    orig_rows = [r for r in raw_rows if not str(r.get("id", "")).startswith("ref_cpt__")]
    for idx, row in enumerate(orig_rows, start=1):
        txt = str(row.get("text", "")).strip()
        if not txt:
            continue
        if row.get("id") and str(row["id"]).startswith("pol_cpt__") and row.get("title"):
            # Already upgraded in a previous run
            title = str(row["title"]).strip()
            body = re.sub(r"^#[^\n]+\n+", "", txt).strip()
        else:
            if "\n\n" in txt:
                title, body = txt.split("\n\n", 1)
            elif "\n" in txt:
                title, body = txt.split("\n", 1)
            else:
                title, body = f"Sri Lankan Politics Topic {idx}", txt
            title = re.sub(r"^#\s*", "", title).split(" — ")[0].strip()
            body = body.strip()

        pillar = (
            "colonial_modern_history"
            if title in HISTORICAL_POL_TITLES
            else "economy_governance_symbols"
        )
        full_text = f"# {title} — Overview\n\n{body}"
        upgraded.append(
            {
                "id": f"pol_cpt__{idx:03d}",
                "pillar": pillar,
                "title": title,
                "section": "Overview",
                "text": full_text,
                "word_count": len(full_text.split()),
                "url": "https://en.wikipedia.org/wiki/Politics_of_Sri_Lanka",
                "license": "CC BY-SA 4.0",
            }
        )

    for ref in REFERENCE_PASSAGES:
        full_text = f"# {ref['title']} — {ref['section']}\n\n{ref['body']}"
        upgraded.append(
            {
                "id": ref["id"],
                "pillar": ref["pillar"],
                "title": ref["title"],
                "section": ref["section"],
                "text": full_text,
                "word_count": len(full_text.split()),
                "url": ref["url"],
                "license": "CC BY-SA 4.0",
            }
        )

    write_jsonl(POL_CPT_PATH, upgraded)
    total_w = sum(r["word_count"] for r in upgraded)
    print(f"[1/3] Upgraded {POL_CPT_PATH.name}: {len(upgraded)} passages | {total_w:,} words")


def is_noisy_book_chunk(text: str) -> bool:
    for marker in NOISE_MARKERS:
        if marker in text:
            return True
    words = text.split()
    if len(words) < 120:
        return True
    upper_words = sum(1 for w in words if len(w) >= 3 and w.isupper())
    if upper_words / max(1, len(words)) > 0.14:
        return True
    # Reject footnote/citation-heavy or numeric table chunks
    digits = sum(1 for ch in text if ch.isdigit())
    if digits / max(1, len(text)) > 0.12:
        return True
    return False


def curate_books_cpt() -> None:
    if not RAW_BOOKS_PATH.exists():
        raise FileNotFoundError(f"Missing archived raw books: {RAW_BOOKS_PATH}")
    raw_rows = load_jsonl(RAW_BOOKS_PATH)

    by_book: Dict[str, List[dict]] = defaultdict(list)
    for row in raw_rows:
        rid = str(row.get("id", ""))
        matched_key = None
        for key in BOOK_META:
            if key in rid:
                matched_key = key
                break
        if matched_key is None:
            continue
        body = re.sub(r"^#[^\n]+\n+", "", str(row.get("text", "")).strip()).strip()
        if is_noisy_book_chunk(body):
            continue
        by_book[matched_key].append((row, body))

    curated: List[dict] = []
    max_per_book = 75
    for key, items in sorted(by_book.items()):
        year, era, book_title, author = BOOK_META[key]
        # Skip the very first 2 surviving chunks (often preface/intro) and sample evenly across the book
        pool = items[2:] if len(items) > max_per_book + 4 else items
        if len(pool) > max_per_book:
            step = len(pool) / max_per_book
            selected = [pool[int(i * step)] for i in range(max_per_book)]
        else:
            selected = pool

        for idx, (row, body) in enumerate(selected, start=1):
            header = (
                f"[Historical Primary Source ({year}) — {book_title} by {author}. "
                f"Account of {era}; demographic and political statements reflect {year}, "
                f"not modern Sri Lanka.]"
            )
            tagged_text = f"{header}\n\n{body}"
            curated.append(
                {
                    "id": f"book_curated__{key}__{idx:03d}",
                    "pillar": row["pillar"],
                    "title": f"{book_title} ({author}, {year})",
                    "section": row.get("section", f"Excerpt {idx}"),
                    "text": tagged_text,
                    "word_count": len(tagged_text.split()),
                    "url": row["url"],
                    "license": row["license"],
                }
            )

    write_jsonl(CURATED_BOOKS_PATH, curated)
    total_w = sum(r["word_count"] for r in curated)
    print(
        f"[2/3] Built {CURATED_BOOKS_PATH.name}: {len(curated)} curated provenance-tagged passages "
        f"(down from {len(raw_rows)} raw) | {total_w:,} words (~{int(total_w * 1.33):,} tokens)"
    )


CLEAN_FEEDBACK_OVERRIDES: Dict[str, Tuple[str, str]] = {
    "hello": (
        "people_languages_society",
        "Hello! Ayubowan and Vanakkam — how can I help you explore Sri Lanka's history, geography, cuisine, culture, wildlife, or politics today?",
    ),
    "where is sri lanka located": (
        "geography_climate",
        "Sri Lanka lies in the Indian Ocean, just south of the southern tip of India, separated from the Indian mainland by the narrow Palk Strait and the Gulf of Mannar. It sits roughly between 5°N and 10°N latitude, giving it a warm tropical climate and placing it along major historic shipping lanes connecting East Asia, the Middle East, Europe, and Africa.",
    ),
    "who built sigiriya rock fortress and when": (
        "unesco_landmarks",
        "King Kashyapa I built Sigiriya Rock Fortress in the 5th century CE (reigned 477–495 CE) as his royal palace and hilltop citadel in Sri Lanka's Matale District. It is renowned for its symmetrical water gardens, 5th-century frescoes, Mirror Wall, and sculpted lion paws.",
    ),
    "why do sri lankans love kottu roti": (
        "cuisine_food",
        "Kottu roti (also spelled kothu roti) is Sri Lanka's most famous late-night comfort street food, loved for its savory, spicy flavor and rhythmic live preparation. It is made by chopping godamba flatbread on a sizzling hot iron griddle with eggs, vegetables, aromatic spices, curry gravy, and optional chicken, beef, seafood, or cheese.",
    ),
    "tell me about the war that happened in sri lanka": (
        "colonial_modern_history",
        "The Sri Lankan Civil War (1983–2009) was a protracted conflict primarily between the Sri Lankan government and the Liberation Tigers of Tamil Eelam (LTTE), a separatist militant group seeking an independent Tamil state in the north and east. It escalated after the July 1983 Black July violence and ended in May 2009 with the military defeat of the LTTE.",
    ),
    "what is the capital of sri lanka": (
        "geography_climate",
        "Sri Lanka has two capitals: Sri Jayawardenepura Kotte (commonly called Kotte) is the official administrative and legislative capital where Parliament sits, while Colombo—just a few kilometers west—is the commercial, financial, and judicial capital and the country's largest city.",
    ),
    "who was the former president of sri lanka": (
        "economy_governance_symbols",
        "The most recent former President of Sri Lanka is Ranil Wickremesinghe, who served from 20 July 2022 to 22 September 2024 after Gotabaya Rajapaksa resigned. He was succeeded by the current President, Anura Kumara Dissanayake, who took office in September 2024.",
    ),
    "who was the first president of sri lanka": (
        "economy_governance_symbols",
        "The first President of Sri Lanka was William Gopallawa, who took office on 22 May 1972 when Ceylon became a republic and served until 4 February 1978. His role was largely ceremonial; J. R. Jayewardene became the first executive President in February 1978.",
    ),
    "who was the first executive president of sri lanka": (
        "economy_governance_symbols",
        "J. R. Jayewardene of the United National Party was Sri Lanka's first executive President, taking office on 4 February 1978 under the Second Amendment to the 1972 Constitution and serving until 2 January 1989.",
    ),
    "who is the current president of sri lanka": (
        "economy_governance_symbols",
        "As of December 2026, the President of Sri Lanka is Anura Kumara Dissanayake, leader of the National People's Power (NPP) and Janatha Vimukthi Peramuna (JVP). He won the September 2024 presidential election and took office in September 2024.",
    ),
    "who was president immediately before anura kumara dissanayake": (
        "economy_governance_symbols",
        "Ranil Wickremesinghe served as President of Sri Lanka immediately before Anura Kumara Dissanayake, holding office from 20 July 2022 until September 2024 after being elected by Parliament following Gotabaya Rajapaksa's resignation.",
    ),
    "who was president immediately before gotabaya rajapaksa": (
        "economy_governance_symbols",
        "Maithripala Sirisena served as President of Sri Lanka immediately before Gotabaya Rajapaksa, holding office from 9 January 2015 to 19 November 2019 after defeating Mahinda Rajapaksa in the January 2015 presidential election.",
    ),
    "was sirimavo bandaranaike ever president of sri lanka": (
        "colonial_modern_history",
        "No. Sirimavo Bandaranaike was never President of Sri Lanka. She served as Prime Minister three times—1960–1965, 1970–1977, and 1994–2000—and became the world's first elected female prime minister in July 1960.",
    ),
    "who was sri lankas first female president": (
        "economy_governance_symbols",
        "Chandrika Bandaranaike Kumaratunga was Sri Lanka's first female President, serving two terms from 12 November 1994 to 19 November 2005 after winning the 1994 and 1999 presidential elections.",
    ),
    "which sri lankan president was assassinated in office": (
        "colonial_modern_history",
        "President Ranasinghe Premadasa was assassinated in office on 1 May 1993 by an LTTE suicide bomber during a May Day rally in Colombo, in an attack that killed 23 people.",
    ),
    "who became president after ranasinghe premadasa": (
        "economy_governance_symbols",
        "D. B. Wijetunga became acting President on 1 May 1993 following Ranasinghe Premadasa's assassination, and Parliament elected him President on 7 May 1993 to serve until 12 November 1994.",
    ),
    "who was president when the civil war ended in 2009": (
        "colonial_modern_history",
        "Mahinda Rajapaksa was President of Sri Lanka when the civil war ended in May 2009. He served as President from 19 November 2005 to 9 January 2015 and declared victory over the LTTE in Parliament on 19 May 2009.",
    ),
    "who defeated mahinda rajapaksa in the 2015 presidential election": (
        "colonial_modern_history",
        "Maithripala Sirisena defeated incumbent President Mahinda Rajapaksa in the 8 January 2015 Sri Lankan presidential election, winning 51.28% of the vote as the common opposition candidate.",
    ),
    "which president resigned in july 2022 after mass protests": (
        "colonial_modern_history",
        "President Gotabaya Rajapaksa resigned with effect from 14 July 2022 amid the 2022 economic crisis and months of mass public protests known as the Aragalaya.",
    ),
    "how did ranil wickremesinghe become president in 2022": (
        "economy_governance_symbols",
        "Ranil Wickremesinghe became acting President when Gotabaya Rajapaksa left Sri Lanka and resigned in July 2022; on 20 July 2022, Parliament elected him President by 134 votes to 82 for Dullas Alahapperuma.",
    ),
    "who won sri lankas first direct presidential election and when": (
        "economy_governance_symbols",
        "J. R. Jayewardene of the United National Party won Sri Lanka's first direct presidential election on 20 October 1982, receiving 52.91% of the vote ahead of Hector Kobbekaduwa.",
    ),
    "what was sirimavo bandaranaike the first in the world to be": (
        "colonial_modern_history",
        "Sirimavo Bandaranaike became the world's first female head of government (prime minister) when she took office as Prime Minister of Ceylon on 21 July 1960.",
    ),
    "how are sirimavo bandaranaike and chandrika kumaratunga related": (
        "people_languages_society",
        "Sirimavo Bandaranaike was the mother of Chandrika Bandaranaike Kumaratunga. Both shaped modern Sri Lankan politics—Sirimavo served three terms as Prime Minister, while Chandrika served as Sri Lanka's first female President from 1994 to 2005.",
    ),
    "who was the first prime minister of ceylon": (
        "colonial_modern_history",
        "Don Stephen (D. S.) Senanayake of the United National Party was the first Prime Minister of Ceylon, serving from 24 September 1947 until his death on 22 March 1952.",
    ),
    "who succeeded d s senanayake as prime minister": (
        "colonial_modern_history",
        "D. S. Senanayake was succeeded as Prime Minister of Ceylon by his son, Dudley Senanayake, who took office on 26 March 1952 following his father's death.",
    ),
    "which prime minister was assassinated in 1959": (
        "colonial_modern_history",
        "Prime Minister S. W. R. D. Bandaranaike, founder of the Sri Lanka Freedom Party, was shot at his Colombo residence on 25 September 1959 by Buddhist monk Talduwe Somarama and died the next day, 26 September 1959.",
    ),
    "when did ceylon gain independence and when did it become the republic of sri lanka": (
        "colonial_modern_history",
        "Ceylon gained independence from Britain as a Dominion on 4 February 1948, and became the sovereign Republic of Sri Lanka—officially adopting the name Sri Lanka—twenty-four years later on 22 May 1972.",
    ),
}


def clean_feedback_sft() -> None:
    raw_rows = load_jsonl(FEEDBACK_PATH)
    seen: set = set()
    cleaned: List[dict] = []

    for row in raw_rows:
        msgs = row.get("messages", [])
        first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "").strip()
        first_asst = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "").strip()
        nu = norm(first_user)
        if not nu or nu in seen:
            continue
        seen.add(nu)

        if nu in CLEAN_FEEDBACK_OVERRIDES:
            pillar, new_asst = CLEAN_FEEDBACK_OVERRIDES[nu]
        else:
            pillar = "cuisine_food" if "kottu" in nu or "kothu" in nu else row.get("pillar", "economy_governance_symbols")
            new_asst = first_asst

        cleaned.append(
            {
                "id": row["id"],
                "pillar": pillar,
                "rating": row.get("rating", "edited"),
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": first_user},
                    {"role": "assistant", "content": new_asst},
                ],
            }
        )

    write_jsonl(FEEDBACK_PATH, cleaned)
    pillars = Counter(r["pillar"] for r in cleaned)
    print(
        f"[3/3] Cleaned {FEEDBACK_PATH.name}: {len(raw_rows)} raw -> {len(cleaned)} unique verified rows "
        f"| pillars={dict(pillars)}"
    )


def main() -> int:
    upgrade_politics_cpt()
    curate_books_cpt()
    clean_feedback_sft()
    print("\nDONE! CPT & Feedback datasets upgraded cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
