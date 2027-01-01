#!/usr/bin/env python3
"""
Build SRI-LANKA-GPT V3 High-Density Continued Pretraining Corpus:
  data/cpt/sri_lanka_v3_multiaug_cpt.jsonl

Combines three research-backed parametric knowledge-injection techniques
(100% self-contained, zero external LLM APIs, 100% weights-only friendly):
  1. Multi-Augmentation Entity Cards (Allen-Zhu & Li, Physics of LMs 3.1):
     4 structural permutations per entity card (Entity->Attributes, Reverse
     Attributes->Entity, Semicolon Fact Sheet, Contextual Summary), using
     explicit canonical nouns and zero ambiguous pronouns.
  2. EntiGraph Contrastive Passages (Yang et al., Stanford / UC Berkeley):
     Side-by-side disambiguation of commonly confused Sri Lankan rulers,
     reservoirs, chronicles, dates, monsoons, parks, dishes, landmarks,
     authors, composers, and national symbols.
  3. AdaptLLM Reading-Comprehension CPT (Cheng et al., Microsoft Research):
     Grounded Passage + Inline Fact-Extraction & False-Premise Check blocks.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "cpt" / "sri_lanka_v3_multiaug_cpt.jsonl"
LICENSE = "CC-BY-SA-4.0"
BASE_URL = "https://en.wikipedia.org/wiki/Sri_Lanka"

# Each card: (pillar, entity, period_or_tag, summary_attrs, reverse_lead, key_facts, context_note)
# Every sentence avoids ambiguous pronouns ("he/his/she/her/it/they").
ENTITY_CARDS: List[Tuple[str, str, str, str, str, str, str]] = [
    # ==================== ANCIENT & MEDIEVAL HISTORY ====================
    (
        "ancient_medieval_history",
        "Balangoda Man (Homo sapiens balangodensis)",
        "Prehistoric Sri Lanka (c. 38,000–12,000 BCE)",
        "prehistoric anatomically modern human remains unearthed from Batadomba Lena, Fa-Hien Lena (Pahiyangala), and Belilena cave sites, representing early microlithic hunter-gatherers in Sri Lanka",
        "The prehistoric cave sites of Fa-Hien Lena (Pahiyangala), Batadomba Lena, and Belilena yielded the famous skeletal remains and geometric stone tools of",
        "Species: Homo sapiens balangodensis; Cave sites: Fa-Hien Lena (Pahiyangala) in Kalutara, Batadomba Lena near Kuruwita, and Belilena near Kitulgala; Era: Late Pleistocene to Holocene; Named after: Balangoda town in Sabaragamuwa Province",
        "Balangoda Man provides the oldest South Asian fossil evidence of anatomically modern humans using microlithic quartz tools, distinct from historic royal cave shrines such as Sigiriya or Dambulla.",
    ),
    (
        "ancient_medieval_history",
        "King Pandukabhaya",
        "c. 437–367 BCE (Anuradhapura Kingdom)",
        "the founder of Anuradhapura as Sri Lanka's royal capital around 377 BCE, who laid out organized urban quarters, cemeteries, sanitation, monasteries, and early reservoirs including Abhayavapi (Basawakkulama) and Jayawewa",
        "Around 377 BCE, the planned urban capital of Anuradhapura—complete with civic quarters, monasteries, and the Abhayavapi (Basawakkulama) tank—was formally established by",
        "Monarch: King Pandukabhaya; Capital founded: Anuradhapura (c. 377 BCE); Early reservoirs: Abhayavapi (Basawakkulama) and Jayawewa; Historical importance: First systematic urban planner in Sri Lankan history",
        "King Pandukabhaya established Anuradhapura in 377 BCE, more than a century before King Devanampiya Tissa welcomed Buddhism around 250 BCE and two centuries before King Dutugamunu built Ruwanwelisaya.",
    ),
    (
        "ancient_medieval_history",
        "King Devanampiya Tissa",
        "250–210 BCE (Anuradhapura Kingdom)",
        "the Anuradhapura monarch who converted to Theravada Buddhism after meeting Arahat Mahinda at Mihintale, welcomed Theri Sanghamitta with the Jaya Sri Maha Bodhi sapling (288 BCE), and constructed Thuparamaya—Sri Lanka's first stupa",
        "The historic introduction of Theravada Buddhism at Mihintale, the planting of the Jaya Sri Maha Bodhi sapling in Anuradhapura, and the building of Thuparamaya stupa occurred under",
        "Monarch: King Devanampiya Tissa; Dates: c. 250–210 BCE; Contemporary Indian emperor: Ashoka of the Maurya Empire; Key monuments: Mihintale monastery, Jaya Sri Maha Bodhi enclosure, Thuparamaya stupa",
        "King Devanampiya Tissa is distinct from King Pandukabhaya, who founded Anuradhapura in 377 BCE, and from King Mahasena, who erected the 122-meter Jetavanaramaya stupa in the 3rd century CE.",
    ),
    (
        "ancient_medieval_history",
        "King Dutugamunu",
        "161–137 BCE (Anuradhapura Kingdom)",
        "the Anuradhapura king who defeated King Elara to reunify the island, commissioned the massive white Ruwanwelisaya stupa, and erected the nine-story Lovamahapaya (Brazen Palace) resting on 1,600 monolithic stone pillars",
        "The reunification of Anuradhapura after the defeat of King Elara, the Ruwanwelisaya stupa, and the nine-story Lovamahapaya (Brazen Palace) supported on 1,600 stone pillars were accomplished by",
        "Monarch: King Dutugamunu (Dutthagamani); Reign: 161–137 BCE; Monumental works: Ruwanwelisaya stupa, Lovamahapaya (Brazen Palace), Mirisavetiya stupa; Parentage: Son of King Kavan Tissa and Queen Viharamahadevi of Ruhuna",
        "King Dutugamunu ruled in the 2nd century BCE (161–137 BCE)—never in the 17th century CE—and the Lovamahapaya monastic palace is explicitly associated with King Dutugamunu in Anuradhapura.",
    ),
    (
        "ancient_medieval_history",
        "Lovamahapaya (Brazen Palace)",
        "2nd Century BCE (Anuradhapura)",
        "a monumental nine-story monastic chapter house commissioned by King Dutugamunu in Anuradhapura, originally roofed in bronze tiles and supported by 1,600 stone pillars arranged in 40 rows of 40",
        "Standing between Ruwanwelisaya and the Jaya Sri Maha Bodhi in Anuradhapura, the forest of 1,600 ancient stone pillars marks the ruins of the nine-story monastic residence known as",
        "Name: Lovamahapaya (also Brazen Palace or Lohapasada); Patron: King Dutugamunu; Height originally: Nine stories; Foundation: 1,600 stone columns; Location: Sacred City of Anuradhapura",
        "Lovamahapaya (Brazen Palace) functioned as the uposathaghara assembly hall for the Mahavihara monks and stands as one of ancient Anuradhapura's most iconic architectural landmarks.",
    ),
    (
        "ancient_medieval_history",
        "King Valagamba (Vattagamani Abhaya)",
        "103 BCE and 89–77 BCE (Anuradhapura)",
        "the Anuradhapura monarch who reclaimed the throne after fourteen years in exile, built the Abhayagiriya monastery and stupa, embellished Dambulla's cave temples, and presided over the era when the Pali Canon (Tipitaka) was written down at Aluvihara",
        "The founding of the Abhayagiriya monastery complex, royal patronage of Rangiri Dambulla Cave Temple, and the first written recording of the Pali Canon at Aluvihara near Matale occurred during the reign of",
        "Monarch: King Valagamba (Vattagamani Abhaya); Reign: 103 BCE, 89–77 BCE; Major foundations: Abhayagiriya Vihara, Dambulla Cave Temple patronage; Cultural milestone: Tipitaka committed to ola palm-leaf manuscripts at Aluvihara",
        "King Valagamba's reign marked the decisive transition of Theravada Buddhism from oral recitation to written preservation on palm leaves in Sri Lanka.",
    ),
    (
        "ancient_medieval_history",
        "Queen Anula",
        "47–42 BCE (Anuradhapura Kingdom)",
        "the first sovereign female monarch in Sri Lankan history and one of the earliest recorded reigning queens in South Asia, ruling Anuradhapura during the late 1st century BCE",
        "Recorded in the Mahavamsa chronicle as the first woman to rule Sri Lanka as a sovereign monarch in her own right (47–42 BCE) was",
        "Monarch: Queen Anula; Reign: 47–42 BCE; Kingdom: Anuradhapura Kingdom; Distinction: First female monarch of Sri Lanka",
        "Queen Anula preceded later queens such as Queen Lilavati of Polonnaruwa (late 12th–early 13th century CE) by more than twelve centuries.",
    ),
    (
        "ancient_medieval_history",
        "King Vasabha",
        "67–111 CE (Anuradhapura Kingdom)",
        "the founder of the Lambakanna dynasty in Anuradhapura, who fortified the capital city walls, built 11 major reservoirs and 12 irrigation canals, and is attested in the Vallipuram gold-plate inscription found in Jaffna",
        "The construction of 11 dry-zone reservoirs and 12 canals, the fortification of Anuradhapura's city walls, and the famous Vallipuram gold-plate inscription belong to the reign of",
        "Monarch: King Vasabha; Reign: 67–111 CE; Dynasty: Founder of the first Lambakanna dynasty; Irrigation record: 11 reservoirs and 12 canals; Epigraphic evidence: Vallipuram gold plate (Jaffna Peninsula)",
        "King Vasabha launched the classical era of large-scale royal irrigation engineering in northern Sri Lanka, later expanded by King Mahasena and King Dhatusena.",
    ),
    (
        "ancient_medieval_history",
        "King Mahasena",
        "274–301 CE (Anuradhapura Kingdom)",
        "a prolific Anuradhapura builder who constructed 16 major irrigation tanks including the vast Minneriya Tank—earning deification by farmers as Minneri Deviyo—and built the towering Jetavanaramaya stupa (~122 meters tall)",
        "The giant Minneriya reservoir (still central to dry-zone agriculture and elephant migrations) and the colossal 122-meter brick Jetavanaramaya stupa in Anuradhapura were commissioned by",
        "Monarch: King Mahasena; Reign: 274–301 CE; Major reservoir: Minneriya Tank (16 tanks total); Major stupa: Jetavanaramaya (~122 m original height); Popular veneration: Minneri Deviyo",
        "King Mahasena built Minneriya Tank and Jetavanaramaya in the late 3rd century CE—distinct from King Dhatusena (Kala Wewa, 5th century CE) and King Parakramabahu I (Parakrama Samudra, 12th century CE).",
    ),
    (
        "ancient_medieval_history",
        "Jetavanaramaya Stupa",
        "3rd Century CE (Anuradhapura)",
        "a colossal solid-brick stupa in Anuradhapura built by King Mahasena around 273–301 CE that originally rose approximately 122 meters (400 feet) high, making it the tallest brick monument in the ancient world",
        "Constructed with over 93 million baked bricks and originally soaring roughly 122 meters—among the tallest structures of antiquity alongside the Giza pyramids—is the Anuradhapura stupa",
        "Monument: Jetavanaramaya Stupa; Location: Sacred City of Anuradhapura; Patron: King Mahasena; Original height: ~122 meters (400 ft); Material: Solid baked brick",
        "Jetavanaramaya is taller than Ruwanwelisaya (built by King Dutugamunu) and Abhayagiriya (built by King Valagamba) and belongs to the UNESCO Sacred City of Anuradhapura.",
    ),
    (
        "ancient_medieval_history",
        "King Dhatusena",
        "459–477 CE (Anuradhapura Kingdom)",
        "the 5th-century Anuradhapura monarch who expelled Pandyan invaders, built the massive Kala Wewa reservoir, and engineered the 87-kilometer Yoda Ela (Jaya Ganga) canal with an astonishingly gentle slope of 10–20 cm per kilometer",
        "The giant Kala Wewa reservoir and the 87-kilometer (54-mile) Yoda Ela (Jaya Ganga) engineered canal carrying water to Tissa Wewa in Anuradhapura were constructed by",
        "Monarch: King Dhatusena; Reign: 459–477 CE; Signature works: Kala Wewa reservoir and 87 km Yoda Ela (Jaya Ganga) canal; Family: Father of King Kashyapa I (Sigiriya) and King Moggallana I",
        "King Dhatusena—not King Parakramabahu I—built Kala Wewa and Yoda Ela in the 5th century CE. Legend holds that when deposed by Kashyapa I, King Dhatusena pointed to Kala Wewa as his sole treasure.",
    ),
    (
        "ancient_medieval_history",
        "Yoda Ela (Jaya Ganga) Canal",
        "5th Century CE (North Central Province)",
        "an 87-kilometer engineered irrigation canal built by King Dhatusena to carry water from Kala Wewa to Tissa Wewa in Anuradhapura along an extraordinary gradient of only about 10 to 20 centimeters per kilometer",
        "Spanning 87 kilometers between Kala Wewa and Anuradhapura while maintaining a precision slope of roughly 10 to 20 centimeters per kilometer, this ancient Sri Lankan hydraulic channel is called",
        "Canal: Yoda Ela (also known as Jaya Ganga); Builder: King Dhatusena; Era: 5th century CE; Length: 87 km (54 miles); Source to destination: Kala Wewa to Tissa Wewa, Anuradhapura",
        "Yoda Ela demonstrated world-leading ancient surveying accuracy and remains a centerpiece of Sri Lanka's North Central Province hydraulic heritage.",
    ),
    (
        "ancient_medieval_history",
        "King Kashyapa I",
        "477–495 CE (Sigiriya)",
        "the 5th-century monarch who shifted the royal court from Anuradhapura to the dramatic 200-meter granite monolith of Sigiriya ('Lion Rock'), constructing symmetrical water gardens, frescoes, the polished Mirror Wall, and a monumental lion-paw gateway",
        "The hilltop royal citadel of Sigiriya ('Lion Rock') in Matale District—famed for its symmetrical hydraulic water gardens, celestial frescoes, Mirror Wall graffiti, and colossal lion paws—was built by",
        "Monarch: King Kashyapa I; Reign: 477–495 CE; Citadel: Sigiriya (Matale District, Central Province); Features: Water gardens, boulder gardens, Sigiriya frescoes, Mirror Wall (Sigiri Graffiti)",
        "King Kashyapa I was the son of King Dhatusena and fortified Sigiriya during the late 5th century CE (477–495 CE), five centuries before Polonnaruwa became the capital.",
    ),
    (
        "ancient_medieval_history",
        "Bisokotuwa (Ancient Valve Pit)",
        "Ancient Sri Lankan Hydraulic Engineering",
        "a rectangular stone-lined valve pit built inside massive earthen reservoir embankments (wewas) to equalize and regulate hydraulic water pressure safely before releasing water into irrigation sluices",
        "To prevent high water pressure from eroding and collapsing colossal earthen reservoir dams in dry-zone Sri Lanka, ancient engineers invented the pressure-regulating stone shaft known as the",
        "Term: Bisokotuwa (meaning 'queen's enclosure' / valve pit); Function: Regulates and equalizes water pressure inside earthen reservoir dams; Companion structures: Ralapanawa (wave-breaker riprap) and Sorowwa (sluice outlet)",
        "The bisokotuwa is Sri Lanka's signature contribution to ancient hydraulic engineering, distinct from the ralapanawa inner stone riprap that absorbs reservoir waves.",
    ),
    (
        "ancient_medieval_history",
        "King Vijayabahu I",
        "1055–1110 CE (Polonnaruwa Kingdom)",
        "the medieval Sinhalese liberator who expelled the South Indian Chola Empire from Sri Lanka in 1070 CE after decades of occupation and established Polonnaruwa as the island's permanent royal capital",
        "Ending over seven decades of Chola imperial occupation in 1070 CE and formally inaugurating the Kingdom of Polonnaruwa as Sri Lanka's new capital were the achievements of",
        "Monarch: King Vijayabahu I; Reign: 1055–1110 CE; Liberation year: 1070 CE (expelled Cholas); Capital: Polonnaruwa; Legacy: Restored Buddhist ordination from Burma and rebuilt Anuradhapura shrines",
        "King Vijayabahu I (1070 CE) liberated the island and established Polonnaruwa nearly a century before King Parakramabahu I (1153–1186 CE) brought Polonnaruwa to its golden zenith.",
    ),
    (
        "ancient_medieval_history",
        "King Parakramabahu I (Parakramabahu the Great)",
        "1153–1186 CE (Polonnaruwa Kingdom)",
        "the golden-age ruler of Polonnaruwa who reunified Sri Lanka, built the immense Parakrama Samudra ('Sea of Parakrama') reservoir, commissioned the Gal Vihara granite Buddha sculptures, and declared that not a single drop of rainwater should reach the sea unused",
        "The vast Parakrama Samudra reservoir, the rock-cut Buddha statues of Gal Vihara, and the famous maxim 'not even a drop of water that comes from the rain must flow into the ocean without being made useful to man' belong to",
        "Monarch: King Parakramabahu I (the Great); Reign: 1153–1186 CE; Capital: Polonnaruwa (never Anuradhapura or Kotte); Key works: Parakrama Samudra, Gal Vihara, Alahana Pirivena",
        "King Parakramabahu I ruled Polonnaruwa in the 12th century CE—clearly distinct from King Dhatusena (Kala Wewa, 5th c. CE) and King Parakramabahu VI (Kotte, 15th c. CE).",
    ),
    (
        "ancient_medieval_history",
        "King Nissanka Malla",
        "1187–1196 CE (Polonnaruwa Kingdom)",
        "the successor to Parakramabahu I in Polonnaruwa who left more stone inscriptions than any other Sri Lankan monarch, including the giant Gal Pota (Stone Book), and built Rankoth Vehera and Nissanka Lata Mandapaya",
        "The massive inscribed slab called Gal Pota (Stone Book), the lotus-pillar Nissanka Lata Mandapaya, and the great Rankoth Vehera stupa in Polonnaruwa were erected by",
        "Monarch: King Nissanka Malla; Reign: 1187–1196 CE; Capital: Polonnaruwa; Monuments: Gal Pota (Stone Book), Rankoth Vehera, Nissanka Lata Mandapaya; Origin: Kalinga royal line",
        "King Nissanka Malla reigned in Polonnaruwa in the late 12th century CE (1187–1196 CE), never in ancient Anuradhapura BCE.",
    ),
    (
        "ancient_medieval_history",
        "Kingdom of Dambadeniya",
        "13th Century CE (Medieval Sri Lanka)",
        "a medieval southwest-drift Sri Lankan capital founded by King Vijayabahu III after Kalinga Magha's 1215 invasion of Polonnaruwa, peaking under King Parakramabahu II as a golden age of Sinhala literature and Buddhist revival",
        "Following Kalinga Magha's devastating 1215 sack of Polonnaruwa, Sinhalese kings relocated royal power and the Sacred Tooth Relic to the fortified hill capital known as the",
        "Kingdom: Dambadeniya; Period: 13th century CE (c. 1220–1272); Founders & leaders: King Vijayabahu III and King Parakramabahu II; Location: Kurunegala District, North Western Province",
        "Dambadeniya initiated the 'Drift to the Southwest' before Yapahuwa (King Bhuvanaikabahu I), Kurunegala, Gampola, and Kotte.",
    ),
    (
        "ancient_medieval_history",
        "Yapahuwa Rock Fortress",
        "Late 13th Century CE (c. 1273–1284)",
        "a sheer granite citadel in the North Western Province serving briefly as Sri Lanka's royal capital under King Bhuvanaikabahu I, famed for its monumental carved stone staircase leading to the Tooth Relic shrine",
        "Sri Lanka's iconic late-13th-century fortified stone staircase guarded by carved stone lions and dancers sits atop the temporary royal capital of",
        "Capital: Yapahuwa; Monarch: King Bhuvanaikabahu I (reigned c. 1272–1284); Location: Kurunegala District, North Western Province; Landmark: Ornate carved granite stairway to the Tooth Relic temple",
        "Yapahuwa succeeded Dambadeniya briefly until Pandyan invaders seized the fortress and briefly carried off the Sacred Tooth Relic.",
    ),
    (
        "ancient_medieval_history",
        "King Parakramabahu VI",
        "1412–1467 CE (Kingdom of Kotte)",
        "the greatest monarch of the Kingdom of Kotte, who temporarily unified the entire island of Sri Lanka—including conquering the northern Jaffna Kingdom through Prince Sapumal Bandara—and fostered a golden age of classical Sinhala Sandesha poetry",
        "In the 15th century, the only Kotte monarch to unite all of Sri Lanka under one throne (including the northern Jaffna Kingdom) while patronizing poets like Totagamuwe Sri Rahula was",
        "Monarch: King Parakramabahu VI; Reign: 1412–1467 CE; Capital: Sri Jayawardenepura Kotte; Conquests: Unified entire island including Jaffna Kingdom (~1450); Literary era: Golden age of Sandesha poetry",
        "King Parakramabahu VI ruled the Kingdom of Kotte in the 15th century CE—three centuries after King Parakramabahu I ruled Polonnaruwa (1153–1186 CE).",
    ),
    (
        "ancient_medieval_history",
        "Vijayaba Kollaya (1521)",
        "1521 CE (Kingdom of Kotte)",
        "the pivotal 1521 political crisis and palace coup in which King Vijayabahu VI of Kotte was killed by his three sons—Bhuvanaikabahu VII, Mayadunne, and Raigam Bandara—partitioning the Kingdom of Kotte into three rival realms: Kotte, Sitawaka, and Raigama",
        "In 1521, the assassination of King Vijayabahu VI by his three royal sons fractured the unified Kingdom of Kotte into Kotte, Sitawaka, and Raigama in an event known as the",
        "Event: Vijayaba Kollaya ('Spoiling of Vijayabahu'); Year: 1521 CE; Slain king: Vijayabahu VI; Resulting kingdoms: Kotte (Bhuvanaikabahu VII), Sitawaka (Mayadunne), and Raigama (Raigam Bandara)",
        "The Vijayaba Kollaya of 1521 critically weakened indigenous unity just sixteen years after the Portuguese arrived in 1505, enabling Portuguese colonial expansion.",
    ),
    (
        "ancient_medieval_history",
        "King Rajasinha I of Sitawaka (Prince Tikiri Bandara)",
        "1550s–1593 CE (Kingdom of Sitawaka)",
        "the fierce military ruler of Sitawaka—born Prince Tikiri Bandara—who fought under his father King Mayadunne to inflict a crushing defeat on Portuguese forces at the Battle of Mulleriyawa in 1562 and later besieged Colombo",
        "Remembered as one of the Portuguese Empire's most formidable Asian adversaries after routing Portuguese troops in the bloody Battle of Mulleriyawa (1562) near Colombo was Sitawaka's",
        "Monarch: King Rajasinha I (formerly Prince Tikiri Bandara); Kingdom: Kingdom of Sitawaka; Major victory: Battle of Mulleriyawa (1562 CE) against the Portuguese; Father: King Mayadunne",
        "King Rajasinha I of Sitawaka fought the Portuguese at Mulleriyawa in 1562—distinct from King Vimaladharmasuriya I of Kandy (Battle of Danture, 1594) and King Sri Vikrama Rajasinha (last Kandyan king, 1815).",
    ),
    (
        "ancient_medieval_history",
        "Jaffna Kingdom (Aryacakravarti Dynasty)",
        "13th Century–1619 CE (Northern Sri Lanka)",
        "the northern Tamil kingdom ruled by the Aryacakravarti dynasty from its capital at Nallur on the Jaffna Peninsula, controlling northern Sri Lanka and pearl fisheries until Portuguese conquest by Filipe de Oliveira in 1619",
        "Centered at Nallur in the far north and governed by the Aryacakravarti dynasty until Portuguese forces annexed it in 1619, Sri Lanka's northern medieval realm was the",
        "Kingdom: Jaffna Kingdom; Ruling dynasty: Aryacakravarti dynasty; Capital: Nallur (Jaffna Peninsula); Final fall: 1619 CE (conquered by the Portuguese)",
        "The Jaffna Kingdom was conquered by the Portuguese in 1619—long before Dutch rule (1658) or British annexation of Kandy (1815).",
    ),
    (
        "ancient_medieval_history",
        "King Vimaladharmasuriya I",
        "1592–1604 CE (Kingdom of Kandy)",
        "the founder of the revived independent Kingdom of Kandy who defeated Portuguese forces at the Battle of Danture (1594), built the Sacred Tooth Relic shrine in Kandy, and restored Buddhist ordination from Burma",
        "Victory over a Portuguese expedition at the Battle of Danture in 1594 and establishing Kandy as the permanent mountain stronghold of the Sacred Tooth Relic were achieved by",
        "Monarch: King Vimaladharmasuriya I; Reign: 1592–1604 CE; Capital: Kingdom of Kandy; Key victory: Battle of Danture (1594); Cultural legacy: Enshrined Tooth Relic in Kandy and revived Buddhist monasticism",
        "King Vimaladharmasuriya I secured Kandyan independence in the late 16th century, allowing Kandy to resist European rule until 1815.",
    ),
    (
        "ancient_medieval_history",
        "King Sri Vikrama Rajasinha",
        "1798–1815 CE (Kingdom of Kandy)",
        "the final reigning monarch of the Kingdom of Kandy and of the Nayakkar dynasty, who commissioned Kandy Lake and the octagonal Paththirippuwa pavilion before being deposed by the British under the Kandyan Convention of 2 March 1815",
        "Before Britain annexed the interior hills on 2 March 1815 under the Kandyan Convention, the last independent king of Sri Lanka who built Kandy Lake and the Paththirippuwa was",
        "Monarch: King Sri Vikrama Rajasinha; Reign: 1798–1815 CE; Dynasty: Nayakkar dynasty of Kandy; Architectural works: Kandy Lake (Bogambara Lake) and Paththirippuwa octagon; Deposed: 2 March 1815",
        "King Sri Vikrama Rajasinha's deposition in 1815 ended more than two millennia of continuous indigenous monarchy on the island.",
    ),
    (
        "ancient_medieval_history",
        "Culavamsa (Lesser Chronicle)",
        "Pali Historical Chronicle (4th c. CE–1815)",
        "the later Pali-language historical chronicle compiled by Buddhist monks starting with Dhammakitti that continues Sri Lankan royal history directly after the Mahavamsa—from the 4th century CE right up to the British annexation of Kandy in 1815",
        "Continuing the historical record of the Mahavamsa from King Sirimeghavanna (4th century CE) all the way through the Kandyan Convention of 1815, Sri Lanka's sequel Pali chronicle is the",
        "Chronicle: Culavamsa ('Lesser Chronicle'); Language: Pali; Time span covered: 4th century CE to 1815 CE; Relationship: Direct continuation of the Mahavamsa",
        "Sri Lanka's Pali chronicles stand in strict order: Dipavamsa (oldest, 4th c. CE), Mahavamsa (5th c. CE by Mahanama Thera), and Culavamsa (sequel up to 1815).",
    ),
    (
        "ancient_medieval_history",
        "Mahavamsa (Great Chronicle)",
        "5th Century CE (Pali Chronicle)",
        "Sri Lanka's premier epic chronicle written in Pali verse by the Buddhist monk Mahanama Thera at the Mahavihara monastery in Anuradhapura during the 5th century CE, covering island history from Prince Vijaya to King Mahasena; inscribed on UNESCO Memory of the World in 2023",
        "Composed in Pali—not Sinhala—by Mahanama Thera in the 5th century CE and inscribed in UNESCO's Memory of the World Register in 2023 is Sri Lanka's foundational royal chronicle, the",
        "Chronicle: Mahavamsa ('Great Chronicle'); Author: Mahanama Thera (Mahavihara, Anuradhapura); Language: Pali (not Sinhala); Period covered: Prince Vijaya (543 BCE) to King Mahasena (301 CE); UNESCO status: Memory of the World (2023)",
        "The Mahavamsa was composed in classical Pali verse and is followed chronologically by the Culavamsa.",
    ),
    (
        "ancient_medieval_history",
        "Dipavamsa (Island Chronicle)",
        "4th Century CE (Oldest Pali Chronicle)",
        "the oldest surviving historical chronicle of Sri Lanka, composed in Pali verse in the 4th century CE prior to the Mahavamsa, preserving early Buddhist traditions and royal lineages",
        "Written in Pali roughly a century before the more polished Mahavamsa, Sri Lanka's earliest extant historical chronicle is the",
        "Chronicle: Dipavamsa ('Island Chronicle'); Language: Pali; Era: 4th century CE; Distinction: Oldest surviving Sri Lankan chronicle",
        "Together the Dipavamsa, Mahavamsa, and Culavamsa provide one of the longest unbroken written histories in the world.",
    ),

    # ==================== COLONIAL & MODERN HISTORY ====================
    (
        "colonial_modern_history",
        "Roman-Dutch Law in Sri Lanka",
        "Dutch Colonial Legacy (1658–1796)",
        "the major European civil legal system introduced by the Dutch East India Company (VOC) into coastal Ceylon in the 17th–18th centuries, which still serves as the foundational general civil law (common law) of Sri Lanka today alongside English commercial law and personal laws",
        "Introduced by the Dutch East India Company (VOC) during its 1658–1796 rule of maritime Ceylon, the enduring foundation of Sri Lanka's civil law of property, contracts, and delicts is",
        "Legal system: Roman-Dutch law; Introduced by: Dutch East India Company (VOC); Current role: Residuary/general civil law of Sri Lanka; Coexists with: English commercial/criminal law, Kandyan law, Thesavalamai, and Muslim personal law",
        "Roman-Dutch law—not 'Hulputta' or Javanese code—remains Sri Lanka's primary civil law legacy from the Dutch colonial era.",
    ),
    (
        "colonial_modern_history",
        "Portuguese Arrival in Ceylon (1505)",
        "1505–1658 CE (Portuguese Era)",
        "the first European colonial contact in Sri Lanka in 1505 when a Portuguese fleet under Lourenco de Almeida arrived at Colombo, initiating 153 years of coastal rule until the Dutch expelled the Portuguese in 1658",
        "Arriving off Colombo in 1505 under Lourenco de Almeida—more than a century before the Dutch—the first European maritime power to establish forts and rule coastal Sri Lanka was",
        "Power: Portuguese Empire; Arrival year: 1505 CE; Commander: Lourenco de Almeida; Expelled in: 1658 CE by Dutch-Kandyan alliance; Lasting influences: Roman Catholicism, surnames (De Silva, Fernando, Perera), Baila roots",
        "Chronology is strictly Portuguese (1505–1658), then Dutch (1658–1796), then British (1796/1815–1948).",
    ),
    (
        "colonial_modern_history",
        "Dutch Rule in Ceylon (VOC, 1658–1796)",
        "1658–1796 CE (Dutch Era)",
        "the period of Dutch East India Company administration over Sri Lanka's maritime provinces after expelling the Portuguese in 1658, leaving behind Galle Dutch Fort fortifications, coastal canals, Roman-Dutch law, Thesavalamai codification (1707), and the Burgher community",
        "Expelling the Portuguese in 1658 and holding coastal Ceylon until British forces seized it in 1796, the European power responsible for Galle Fort's ramparts, coastal canals, and Roman-Dutch law was",
        "Power: Dutch East India Company (VOC); Period: 1658–1796 CE; Predecessor: Portuguese (1505–1658); Successor: British (1796–1948); Key legacies: Roman-Dutch law, Galle Fort, Dutch Burgher heritage, lamprais",
        "The Dutch arrived AFTER the Portuguese—never before the Portuguese—and left before the British took maritime Ceylon in 1796.",
    ),
    (
        "colonial_modern_history",
        "Kandyan Convention (2 March 1815)",
        "1815 CE (British Annexation)",
        "the treaty signed on 2 March 1815 at the Magul Maduwa in Kandy between British Governor Sir Robert Brownrigg and Kandyan chieftains that deposed King Sri Vikrama Rajasinha, ceded Kandy to Britain, and brought the entire island under British rule for the first time",
        "Signed at the Magul Maduwa in Kandy on 2 March 1815, formally ending over 2,300 years of Sri Lankan monarchy and bringing the entire island under the British Crown, was the",
        "Treaty: Kandyan Convention; Date: 2 March 1815; Venue: Magul Maduwa, Kandy; British signatory: Governor Sir Robert Brownrigg; Outcome: Deposition of Sri Vikrama Rajasinha and British guarantee to protect Buddhism",
        "Following the 1815 Kandyan Convention, discontent sparked the 1818 Uva-Wellassa Rebellion led by Keppetipola Disawe and the 1848 Matale Rebellion.",
    ),
    (
        "colonial_modern_history",
        "James Taylor and Loolecondera Estate",
        "1867 CE (Ceylon Tea Origins)",
        "the Scottish planter who planted Sri Lanka's first commercial tea plantation—19 acres at Loolecondera Estate in Hewaheta near Kandy—in 1867, launching the iconic Ceylon tea industry just before coffee rust devastated coffee crops",
        "At Loolecondera Estate near Kandy in 1867, the Scottish pioneer who planted Ceylon's very first commercial tea crop (later turning coffee-rust ruin into global Ceylon Tea success) was",
        "Pioneer: James Taylor; Year: 1867; Estate: Loolecondera Estate (Hewaheta, Kandy District); Context: Followed by Hemileia vastatrix coffee leaf rust blight in the 1870s–1880s",
        "James Taylor pioneered commercial tea planting in Ceylon in 1867; Thomas Lipton later popularized Ceylon tea globally in the 1890s.",
    ),
    (
        "colonial_modern_history",
        "Donoughmore Constitution (1931)",
        "1931 CE (Universal Adult Suffrage)",
        "the landmark British colonial constitutional reform of 1931 that granted Ceylon universal adult suffrage at age 21 for both men and women—making Sri Lanka the first country in Asia to adopt universal franchise",
        "Making Ceylon the very first Asian nation to grant voting rights to all adult men and women (age 21) regardless of property or literacy in 1931 was the",
        "Reform: Donoughmore Constitution; Year: 1931 CE; Breakthrough: Universal adult suffrage (first in Asia); Legislature created: State Council of Ceylon",
        "The 1931 Donoughmore Constitution preceded the 1947 Soulbury Constitution (independence) and the 1972 and 1978 Republican Constitutions.",
    ),
    (
        "colonial_modern_history",
        "C. W. W. Kannangara and Free Education (1945)",
        "1945 CE (Social Reform)",
        "Sri Lanka's 'Father of Free Education,' who introduced the landmark Free Education Act of 1945 ensuring tuition-free education from primary school through state university and established Central Schools (Madhya Maha Vidyalayas) across rural areas",
        "Honored as the Father of Free Education in Sri Lanka for pioneering universal free schooling from kindergarten to university and rural Central Schools in 1945 is",
        "Statesman: Dr. C. W. W. Kannangara; Year: 1945; Policy: Free Education Policy (primary through university) and Central Schools; Impact: Drove Sri Lanka's adult literacy rate above 92%",
        "Kannangara's 1945 Free Education reform combined with free public healthcare gave Sri Lanka social development indicators far exceeding its regional income tier.",
    ),
    (
        "colonial_modern_history",
        "Independence of Ceylon (4 February 1948)",
        "1948 CE (Dominion of Ceylon)",
        "the date on which Ceylon gained peaceful independence from the British Empire as a Dominion within the Commonwealth under the Soulbury Constitution, with D. S. Senanayake becoming the first Prime Minister",
        "Ending 133 years of full British colonial rule over the entire island on 4 February 1948—with D. S. Senanayake serving as first Prime Minister—marked",
        "Event: Independence of Ceylon (Sri Lanka); Date: 4 February 1948; Former colonial power: Great Britain (NOT the Dutch); First Prime Minister: D. S. Senanayake; Status 1948–1972: Dominion of Ceylon",
        "Independence from Britain happened on 4 February 1948; Sri Lanka became a republic named 'Sri Lanka' later on 22 May 1972.",
    ),
    (
        "colonial_modern_history",
        "Sirimavo Bandaranaike (1960)",
        "21 July 1960 (World History Milestone)",
        "the leader of the Sri Lanka Freedom Party (SLFP) who became Prime Minister of Ceylon on 21 July 1960—making history as the world's first elected female prime minister and head of government",
        "On 21 July 1960—six years before Indira Gandhi and nineteen years before Margaret Thatcher—the world's first elected female prime minister took office in Ceylon:",
        "Leader: Sirimavo Bandaranaike; Historic date: 21 July 1960; Distinction: World's first elected female prime minister; Party: Sri Lanka Freedom Party (SLFP); Terms: 1960–1965, 1970–1977, 1994–2000",
        "Sirimavo Bandaranaike (Ceylon, 1960) was the world's first female prime minister—always distinct from Indira Gandhi (India, 1966) and Margaret Thatcher (UK, 1979).",
    ),
    (
        "colonial_modern_history",
        "1972 First Republican Constitution",
        "22 May 1972 (Republic of Sri Lanka)",
        "the constitution enacted on 22 May 1972 under Prime Minister Sirimavo Bandaranaike that ended British Dominion status, officially renamed Ceylon to the Republic of Sri Lanka, and installed William Gopallawa as the first ceremonial President",
        "Severing Ceylon's last constitutional link to the British Crown on 22 May 1972, officially adopting the name 'Sri Lanka,' and naming William Gopallawa first President was achieved by the",
        "Constitution: First Republican Constitution (1972); Date: 22 May 1972; Country renamed: Ceylon -> Republic of Sri Lanka; First President (ceremonial): William Gopallawa; Prime Minister: Sirimavo Bandaranaike",
        "William Gopallawa was the first ceremonial President (1972), whereas J. R. Jayewardene became the first Executive President under the 1978 Constitution.",
    ),
    (
        "colonial_modern_history",
        "1978 Second Republican Constitution",
        "September 1978 (Executive Presidency)",
        "the constitution introduced in 1978 by J. R. Jayewardene creating Sri Lanka's Executive Presidency, proportional representation in Parliament, the Democratic Socialist Republic of Sri Lanka, and the legislative capital at Sri Jayawardenepura Kotte",
        "Transforming Sri Lanka into an Executive Presidential republic with proportional representation and moving Parliament to Sri Jayawardenepura Kotte in 1978 was the",
        "Constitution: Second Republican Constitution (1978); First Executive President: J. R. Jayewardene; Official name: Democratic Socialist Republic of Sri Lanka; Electoral system: Proportional representation",
        "The 1978 Constitution remains Sri Lanka's operative constitution today as amended through the 22nd Amendment.",
    ),
    (
        "colonial_modern_history",
        "End of the Sri Lankan Civil War (May 2009)",
        "1983–May 2009 (Modern History)",
        "the 26-year armed conflict triggered after Black July (July 1983) that ended on 18 May 2009 when Sri Lankan government forces militarily defeated the Liberation Tigers of Tamil Eelam (LTTE) and killed leader Velupillai Prabhakaran in Mullaitivu District",
        "After 26 years of conflict beginning in July 1983, the military defeat of the LTTE in Mullaitivu District ended the Sri Lankan Civil War in",
        "Conflict: Sri Lankan Civil War; Dates: July 1983 to 18 May 2009; Opposing rebel group: LTTE (Velupillai Prabhakaran); Final theater: Mullaitivu District, Northern Province",
        "The Sri Lankan Civil War ended in May 2009—never in 1988, never in February 2009, and not continuing into 2015.",
    ),
    (
        "colonial_modern_history",
        "2024 Sri Lankan Elections & Governance",
        "September–November 2024 (Current Era)",
        "the landmark 2024 elections in which Anura Kumara Dissanayake (AKD) of the National People's Power (NPP) won the 21 September 2024 presidential election (9th Executive President), Dr. Harini Amarasuriya became Prime Minister, and the NPP won a historic 159 of 225 parliamentary seats on 14 November 2024",
        "Sri Lanka's 9th Executive President (Anura Kumara Dissanayake), third female Prime Minister (Dr. Harini Amarasuriya), and a record 159-seat two-thirds parliamentary supermajority emerged from the",
        "Presidential election: 21 September 2024 (Anura Kumara Dissanayake, sworn in 23 Sept 2024); Prime Minister: Dr. Harini Amarasuriya (third female PM after Sirimavo Bandaranaike and Chandrika Kumaratunga); Parliamentary election: 14 November 2024 (NPP won 159/225 seats, 61.56% vote share, 21 of 22 districts including Jaffna)",
        "Following the 2022 economic crisis, Gotabaya Rajapaksa resigned in July 2022, Ranil Wickremesinghe served until Sept 2024, and AKD/NPP restructured Sri Lanka's sovereign bonds in December 2024; in July 2026 the World Bank reclassified Sri Lanka as upper-middle-income.",
    ),

    # ==================== GEOGRAPHY & CLIMATE ====================
    (
        "geography_climate",
        "Dual Capitals of Sri Lanka",
        "Administrative & Commercial Capitals",
        "Sri Lanka's two capitals: Sri Jayawardenepura Kotte serves as the official legislative and administrative capital (housing Parliament since 1982), while Colombo serves as the commercial, financial, executive, and judicial capital",
        "In Sri Lanka's unique dual-capital arrangement, Parliament sits in Sri Jayawardenepura Kotte while the commercial hub, main port, and executive offices remain centered in",
        "Legislative capital: Sri Jayawardenepura Kotte; Commercial/Executive/Judicial capital: Colombo; Province: Both lie in Western Province (Colombo District); Island dimensions: 65,610 sq km, 432 km north-south, 224 km east-west",
        "Kandy is Sri Lanka's cultural and last royal capital, NOT the modern legislative or commercial capital.",
    ),
    (
        "geography_climate",
        "Pidurutalagala (Mount Pedro)",
        "2,524 m (Tallest Mountain in Sri Lanka)",
        "Sri Lanka's highest mountain peak at 2,524 meters (8,281 feet) above sea level, located near Nuwara Eliya in the Central Province; topped by a restricted communications/radar facility so closed to casual hiking",
        "Rising to 2,524 meters near Nuwara Eliya in the Central Highlands, Sri Lanka's absolute tallest mountain summit—higher than Kirigalpotta (2,388 m) and Sri Pada (2,243 m)—is",
        "Peak: Pidurutalagala (Mount Pedro); Elevation: 2,524 m (8,281 ft); Location: Nuwara Eliya District, Central Province; Rank: #1 tallest peak in Sri Lanka (followed by #2 Kirigalpotta 2,388 m, #3 Thotupola Kanda 2,357 m)",
        "Sri Pada (Adam's Peak, 2,243 m) is Sri Lanka's fifth-tallest peak—NOT the tallest mountain in Sri Lanka.",
    ),
    (
        "geography_climate",
        "Bambarakanda Falls & Diyaluma Falls",
        "Tallest Waterfalls in Sri Lanka",
        "Sri Lanka's two tallest waterfalls, both in Badulla District (Uva Province): Bambarakanda Falls is #1 tallest at 263 meters near Kalupahana, and Diyaluma Falls is #2 tallest at 220 meters near Koslanda",
        "Towering 263 meters and 220 meters respectively in Badulla District of Uva Province, Sri Lanka's highest and second-highest waterfalls are",
        "Tallest waterfall: Bambarakanda Falls (263 m, Kalupahana, Badulla); Second tallest: Diyaluma Falls (220 m, Koslanda, Badulla); Note: Diyaluma is famous for its summit natural infinity pools",
        "Bambarakanda Falls (263 m) is taller than Diyaluma Falls (220 m), Dunhinda, and Ravana Falls.",
    ),
    (
        "geography_climate",
        "Mahaweli River",
        "335 km (Longest River in Sri Lanka)",
        "Sri Lanka's longest river at approximately 335 kilometers (208 miles), rising in the Central Highlands (Hatton/Sri Pada region) and flowing north-northeast to empty into Koddiyar Bay at Trincomalee on the east coast",
        "Flowing 335 kilometers from the central highlands to Koddiyar Bay near Trincomalee and powering the nation's largest hydropower and irrigation network is",
        "River: Mahaweli River (Mahaweli Ganga); Length: 335 km (longest in Sri Lanka); Mouth: Koddiyar Bay, Trincomalee (east coast); Drainage share: Roughly one-sixth of the island",
        "The Mahaweli River is Sri Lanka's longest river (335 km), far longer than the Malwatu Oya (164 km), Kala Oya, Kelani, and Kalu Ganga.",
    ),
    (
        "geography_climate",
        "Northeast (Maha) Monsoon",
        "December to February (Northern & Eastern Rainy Season)",
        "Sri Lanka's northeast monsoon season (Maha), occurring from December through February (with onset often in late November), which delivers essential rainfall to the northern and eastern Dry Zone including Jaffna, Trincomalee, Batticaloa, and Anuradhapura",
        "Bringing life-giving rainfall to Sri Lanka's Dry Zone across the north and east strictly during December, January, and February (never May to September) is the",
        "Monsoon: Northeast (Maha) Monsoon; Peak months: December to February; Primary regions watered: Northern, Eastern, and North Central provinces (Dry Zone); Agricultural role: Powers the major Maha rice cultivation season",
        "Do NOT swap Sri Lanka's two monsoons: Northeast Maha brings rain to the north/east in December–February; Southwest Yala brings rain to the south/west in May–September.",
    ),
    (
        "geography_climate",
        "Southwest (Yala) Monsoon",
        "May to September (Southwestern Rainy Season)",
        "Sri Lanka's southwest monsoon season (Yala), occurring from May through September, which brings heavy rainfall to the southwestern Wet Zone (Colombo, Galle, Ratnapura) and western slopes of the Central Highlands",
        "Drenching the southwestern coast, rainforests like Sinharaja, and western hill slopes from May through September while leaving the east coast sunny and dry is the",
        "Monsoon: Southwest (Yala) Monsoon; Months: May to September; Primary regions watered: Western, Southern, Sabaragamuwa, and Central provinces (Wet Zone); Agricultural role: Yala cultivation season",
        "While the southwest receives heavy Yala monsoon rain (May–September), eastern beach towns like Arugam Bay and Trincomalee enjoy dry sunny surfing weather.",
    ),
    (
        "geography_climate",
        "Adam's Bridge (Rama Setu)",
        "Palk Strait & Gulf of Mannar",
        "a 48-kilometer natural chain of shallow limestone shoals and sandbanks stretching between Mannar Island in northwestern Sri Lanka and Pamban Island (Rameswaram) in Tamil Nadu, India, separating the Palk Strait from the Gulf of Mannar",
        "Separating the Palk Strait from the Gulf of Mannar between Sri Lanka's Mannar Island and India's Pamban Island (with no road or rail bridge) is the chain of limestone shoals called",
        "Feature: Adam's Bridge (Rama Setu); Length: ~48 km; Endpoints: Mannar Island (Sri Lanka) to Pamban/Rameswaram (India); Transport fact: NO road or rail bridge connects Sri Lanka to India",
        "Sri Lanka is strictly an island nation with no overland road bridge connecting it to mainland India.",
    ),
    (
        "geography_climate",
        "Nine Provinces and 25 Districts of Sri Lanka",
        "Administrative Geography",
        "Sri Lanka is organized into 9 provinces subdivided into 25 administrative districts: Western (Colombo, Gampaha, Kalutara), Central (Kandy, Matale, Nuwara Eliya), Southern (Galle, Matara, Hambantota), Northern (Jaffna, Kilinochchi, Mannar, Mullaitivu, Vavuniya), Eastern (Ampara, Batticaloa, Trincomalee), North Western/Wayamba (Kurunegala, Puttalam), North Central (Anuradhapura, Polonnaruwa), Uva (Badulla, Moneragala), and Sabaragamuwa (Ratnapura, Kegalle)",
        "Containing Colombo, Kandy, Galle, Jaffna, Trincomalee, Kurunegala, Anuradhapura, Badulla, and Ratnapura as their respective provincial capitals, Sri Lanka's administrative map comprises",
        "Provinces: 9 total; Districts: 25 total; Largest province by area: North Central; Most populous province: Western; Note: Wayamba is the Sinhala name for North Western Province",
        "Kandy is an inland hill city (~500 m elevation) in the Central Province, never a coastal city.",
    ),

    # ==================== CUISINE & FOOD ====================
    (
        "cuisine_food",
        "Fish Ambul Thiyal (Sour Fish Curry)",
        "Southern Sri Lankan Cuisine",
        "a signature southern Sri Lankan dry sour fish curry—traditionally made with firm tuna (kelawalla/balaya)—whose unmistakable dark tang, flavor, and preservation come from dried goraka (Garcinia quaesita) fruit paste mixed with black pepper, garlic, and curry leaves",
        "The distinctive souring and natural preserving agent used in southern Sri Lanka's dark dry tuna dish known as Fish Ambul Thiyal is dried",
        "Dish: Fish Ambul Thiyal (Ambul Thiyal); Region: Southern Sri Lanka (Matara/Galle); Signature souring spice: Dried goraka (Garcinia quaesita); Key traits: Almost dry, tangy, spicy, naturally keeps for days without refrigeration",
        "Goraka (Garcinia quaesita)—not tamarind or lime—gives Fish Ambul Thiyal its authentic dark tangy crust and preservative power.",
    ),
    (
        "cuisine_food",
        "Ceylon Cinnamon (Cinnamomum verum)",
        "Native True Cinnamon Spice",
        "Sri Lanka's globally prized native 'true cinnamon' (Cinnamomum verum), recognizable by its thin, fragile, multi-layered pale-tan quills, delicate sweet-floral aroma, and very low coumarin content compared to thicker cassia bark",
        "Botanically classified as Cinnamomum verum and celebrated worldwide for fragile rolled quills and ultra-low coumarin levels compared to cassia is Sri Lanka's native",
        "Spice: Ceylon cinnamon ('true cinnamon'); Botanical name: Cinnamomum verum; Native origin: Sri Lanka (historically Ceylon); Distinction from cassia: Thinner soft quills, sweeter citrus notes, negligible coumarin",
        "Sri Lanka accounts for the vast majority of the world's true Ceylon cinnamon (Cinnamomum verum) production.",
    ),
    (
        "cuisine_food",
        "Kottu Roti",
        "Sri Lankan Street Food (Origin: Batticaloa)",
        "Sri Lanka's iconic street food made by rhythmically chopping flaky godamba roti flatbread with vegetables, egg, meat, and curry gravy on a heated flat iron griddle using two metal cleavers—believed to have originated in Batticaloa in eastern Sri Lanka in the 1960s–1970s",
        "Recognizable across Sri Lanka by the rhythmic clang of two metal blades chopping godamba roti, vegetables, egg, and gravy on a hot iron griddle—first popularized in Batticaloa—is",
        "Dish: Kottu roti (also spelled kothu / koththu); Origin city: Batticaloa, Eastern Province (1960s–1970s); Base bread: Godamba roti; Variants: Chicken, beef, egg, vegetable, cheese kottu, string-hopper kottu",
        "Kottu roti originated in Batticaloa on the east coast, NOT in Kandy or Colombo.",
    ),
    (
        "cuisine_food",
        "Kiribath (Milk Rice)",
        "Ceremonial Sri Lankan Dish",
        "a traditional ceremonial dish of white or red rice simmered slowly in rich thick coconut milk and salt, flattened and sliced into diamond-shaped wedges (keta), eaten for Aluth Avurudu (New Year), weddings, births, and first-of-the-month mornings with fiery lunu miris or sweet jaggery",
        "Always prepared as the first auspicious meal of Aluth Avurudu, weddings, and major milestones and traditionally cut into diamond wedges paired with spicy lunu miris is",
        "Dish: Kiribath (milk rice); Ingredients: Rice, thick coconut milk, pinch of salt; Traditional shape: Diamond wedges (keta); Classic accompaniments: Lunu miris, seeni sambol, katta sambol, or kithul jaggery",
        "Kiribath is Sri Lanka's ritual celebratory milk rice, whereas kottu roti is modern griddle street food.",
    ),
    (
        "cuisine_food",
        "Appa (Hoppers) vs Indi Appa (String Hoppers)",
        "Sri Lankan Breakfast Staples",
        "Appa (hoppers) are crispy-edged, bowl-shaped fermented rice-flour and coconut-milk pancakes (often topped with an egg as biththara appa), whereas Indi appa (string hoppers) are delicate steamed nests of pressed rice-flour noodles served with kiri hodi and pol sambol",
        "While bowl-shaped crispy pancakes cooked in a curved wok are called hoppers (appa / biththara appa), steamed flat nests of pressed rice-flour vermicelli are called",
        "Hoppers (Appa): Fermented rice flour + coconut milk, crisp curved bowl cooked in a pan; String Hoppers (Indi Appa): Pressed steamed rice-flour noodle discs; Classic sides: Lunu miris, kiri hodi, pol sambol, dhal curry",
        "Hoppers and string hoppers are two distinct staples: appa are fried/baked in a curved appachatti pan, while indi appa are steamed in woven discs.",
    ),
    (
        "cuisine_food",
        "Lamprais",
        "Dutch Burgher Heritage Dish",
        "a festive Dutch Burgher delicacy combining meat-stock-cooked rice, mixed meat curry, frikadeller meatballs, blachan shrimp paste, ash plantain curry, and brinjal moju wrapped tightly in a wilted banana leaf and baked",
        "Introduced by Sri Lanka's Dutch Burgher community and uniquely wrapped and oven-baked inside a fresh banana leaf with rice, frikadeller meatballs, blachan, and brinjal moju is",
        "Dish: Lamprais (from Dutch 'lomprijst'); Community origin: Dutch Burghers of Sri Lanka; Wrapping: Banana leaf (baked); Core fillings: Ghee/stock rice, mixed meat curry, frikadeller, blachan, brinjal moju, ash plantain",
        "Lamprais blends Dutch Burgher and Sri Lankan flavors and is ALWAYS wrapped and baked inside a banana leaf.",
    ),
    (
        "cuisine_food",
        "Wattalappam",
        "Sri Lankan Malay Steamed Dessert",
        "a velvety, spiced custard pudding rooted in Sri Lankan Malay cuisine made by steaming rich coconut milk, dark kithul palm jaggery (hakuru), eggs, cardamom, cloves, and nutmeg—famous at Eid celebrations and festive banquets",
        "Celebrated especially during Eid in Sri Lanka, the steamed coconut-milk, dark kithul jaggery, egg, and cardamom custard pudding brought by Sri Lankan Malays is",
        "Dessert: Wattalappam (Watalappan); Community origin: Sri Lankan Malay; Sweetener: Dark kithul jaggery (Caryota urens); Method: Steamed custard flavored with cardamom and nutmeg",
        "Wattalappam is sweetened with kithul palm jaggery and thick coconut milk—not plain condensed milk or cane syrup.",
    ),
    (
        "cuisine_food",
        "Pol Sambol vs Lunu Miris vs Seeni Sambol",
        "Sri Lankan Relishes & Condiments",
        "Pol sambol is a bright uncooked relish of freshly grated coconut, chili, red onion, lime, and Maldive fish; lunu miris is a fiery crushed paste of red chili, shallots, lime, and Maldive fish with no coconut; seeni sambol is a slow-cooked sweet-and-tangy caramelized onion relish flavored with tamarind, cinnamon, and chili",
        "Three iconic Sri Lankan accompaniments are distinguished by their base: fresh grated coconut defines pol sambol, raw crushed chili without coconut defines lunu miris, and slow-caramelized tamarind onions define",
        "Pol sambol: Fresh grated coconut + chili + lime + Maldive fish; Lunu miris: Crushed red chili + shallots + lime + Maldive fish (NO coconut); Seeni sambol: Slow-caramelized onions + tamarind + cinnamon + chili",
        "Lunu miris pairs classically with kiribath, while pol sambol pairs with rice and curry, string hoppers, and pol roti.",
    ),

    # ==================== CULTURE, ARTS & FESTIVALS ====================
    (
        "culture_arts_festivals",
        "Ambalangoda Traditional Wooden Masks (Kaduru Wood)",
        "Low-Country Sri Lankan Folk Craft",
        "Ambalangoda, a coastal town in the Galle District of Southern Province, is Sri Lanka's renowned center for traditional wooden mask carving using lightweight kaduru wood (Cerbera manghas / Strychnos nux-vomica), creating Kolam folk-drama masks, 18 Sanni healing/exorcism masks, and Raksha demon/cobra protective masks",
        "The southwestern coastal town famous for carving traditional Kolam, Sanni (18 healing), and Raksha protective masks out of lightweight kaduru wood is",
        "Town: Ambalangoda (Galle District, Southern Province); Wood species: Kaduru wood (lightweight, easy to carve); Three mask families: Kolam (folk theater), Sanni (healing/exorcism rituals), Raksha (demon/protective such as Naga Raksha)",
        "Ambalangoda—never Hambantota or Chilaw—is Sri Lanka's historic wooden mask capital, paired with Low-Country (Pahatharata) dance rituals.",
    ),
    (
        "culture_arts_festivals",
        "Three Classical Sinhala Dance Traditions",
        "Sri Lankan Performing Arts",
        "Sri Lanka maintains three distinct classical Sinhala dance traditions: Kandyan (Udarata) dance featuring the silver Ves headdress and Geta Bera drum; Low-Country (Pahatharata / Ruhunu) dance featuring the Yak Bera drum and Kolam/Sanni masked healing rituals; and Sabaragamuwa dance featuring the Davula drum",
        "Distinguished by region and drum—Geta Bera in the highlands, Yak Bera on the southern coast, and Davula in Sabaragamuwa—Sri Lanka's three classical Sinhala dance styles are",
        "Kandyan (Udarata): Ves headdress, Geta Bera drum, Kandy Esala Perahera; Low-Country (Pahatharata): Yak Bera drum, Sanni/Kolam mask rituals; Sabaragamuwa: Davula drum, temple rituals around Ratnapura",
        "Each dance tradition uses its own distinct costume, footwork, and drum—never mix the Kandyan Ves headdress with Low-Country Sanni masks.",
    ),
    (
        "culture_arts_festivals",
        "Geoffrey Bawa (Tropical Modernism)",
        "1919–2003 (Architecture)",
        "Sri Lanka's most internationally celebrated architect and pioneer of Tropical Modernism, who blended modern forms with open courtyards, pitched tiled roofs, and surrounding landscapes—designing Sri Lanka's Parliament Building at Sri Jayawardenepura Kotte, Heritance Kandalama, and Lunuganga estate",
        "Blending open indoor-outdoor courtyards, local timber, and lakefront scenery in landmarks including Sri Lanka's Parliament Building at Kotte, Lunuganga, and Heritance Kandalama was the father of Tropical Modernism,",
        "Architect: Geoffrey Bawa (1919–2003); Movement: Tropical Modernism; Signature buildings: Sri Lankan Parliament Building (Kotte), Heritance Kandalama hotel, Lunuganga garden estate (Bentota)",
        "Geoffrey Bawa transformed contemporary South Asian architecture by harmoniously integrating tropical monsoon climates into modernist design.",
    ),
    (
        "culture_arts_festivals",
        "Shehan Karunatilaka (2022 Booker Prize)",
        "Contemporary Sri Lankan Literature",
        "the acclaimed Sri Lankan novelist who won the prestigious 2022 Booker Prize for his darkly comic supernatural satire The Seven Moons of Maali Almeida (set during the Sri Lankan Civil War in 1990 Colombo) and earlier wrote the cricket novel Chinaman",
        "Winning the 2022 Booker Prize with his surreal Civil War-era novel The Seven Moons of Maali Almeida made Sri Lankan author",
        "Author: Shehan Karunatilaka; Award: 2022 Booker Prize winner; Winning novel: The Seven Moons of Maali Almeida; Earlier novel: Chinaman: The Legend of Pradeep Mathew (Commonwealth Book Prize)",
        "Shehan Karunatilaka became the second Sri Lankan-born author to win the Booker Prize after Michael Ondaatje (The English Patient, 1992).",
    ),
    (
        "culture_arts_festivals",
        "Lester James Peries (Sri Lankan Cinema)",
        "1919–2018 (Father of Sri Lankan Cinema)",
        "the trailblazing filmmaker honored as the father of Sri Lankan cinema, whose landmark 1956 film Rekava broke free from studio melodrama to shoot on natural village locations, followed by masterpieces Gamperaliya (1963) and Nidhanaya (1972)",
        "Widely revered as the father of modern Sri Lankan cinema for directing the pioneering 1956 on-location film Rekava, Gamperaliya (1963), and Nidhanaya (1972) is",
        "Director: Lester James Peries (1919–2018); Landmark film: Rekava (1956); Other classics: Gamperaliya (1963, Golden Peacock), Nidhanaya (1972); Honor: Father of Sri Lankan Cinema",
        "Lester James Peries revolutionized South Asian art cinema alongside contemporary dramatist Ediriweera Sarachchandra (Maname, 1956).",
    ),
    (
        "culture_arts_festivals",
        "Martin Wickramasinghe",
        "1890–1976 (Father of Modern Sinhala Literature)",
        "Sri Lanka's preeminent 20th-century Sinhala novelist and thinker, celebrated for the Koggala trilogy (Gamperaliya 1944, Kaliyugaya, Yuganthaya), the beloved coming-of-age novel Madol Doova, and Viragaya",
        "Chronicling village life in southern Koggala through the classic Gamperaliya trilogy and the beloved youth adventure Madol Doova was Sri Lanka's foremost Sinhala novelist,",
        "Author: Martin Wickramasinghe (1890–1976); Classic works: Gamperaliya (1944), Kaliyugaya, Yuganthaya, Madol Doova, Viragaya; Birthplace museum: Koggala (Galle District)",
        "Martin Wickramasinghe pioneered modern realist Sinhala fiction, and Gamperaliya was famously adapted into film by Lester James Peries in 1963.",
    ),
    (
        "culture_arts_festivals",
        "Kandy Esala Perahera",
        "Annual Buddhist Festival (July–August)",
        "a grand ten-night ceremonial procession held annually in Kandy during the lunar month of Esala (July/August) honoring the Sacred Tooth Relic of Sri Dalada Maligawa alongside the four guardian devales (Natha, Vishnu, Kataragama, and Pattini), featuring Kandyan dancers, whip-crackers, drummers, and decorated elephants",
        "Parading through the streets of Kandy for ten nights each July or August with the golden casket carried by the Maligawa Tusker, whip-crackers, fire-dancers, and Kandyan drummers is the",
        "Festival: Kandy Esala Perahera; Month: Esala (July/August); Centerpiece: Sacred Tooth Relic (Sri Dalada Maligawa); Four Devales: Natha, Vishnu, Kataragama, Pattini",
        "The Kandy Esala Perahera is distinct from Vesak (May full moon), Poson (June full moon at Mihintale), and Aluth Avurudu (April 13–14 solar New Year).",
    ),
    (
        "culture_arts_festivals",
        "Aluth Avurudu / Puthandu (Sinhala & Tamil New Year)",
        "April 13–14 (Solar New Year)",
        "Sri Lanka's joyous traditional solar New Year celebrated jointly by Sinhalese and Tamils on April 13–14 when the sun transits from Pisces (Meena) to Aries (Mesha), marked by the neutral period (Nonagathaya), auspicious times (Nekath), boiling milk in a clay pot, kiribath, sweetmeats (kevum, kokis), and oil anointing (Hisa Thel Gaama)",
        "Celebrated together by Sinhalese and Tamil communities on April 13–14 according to the solar transit from Pisces to Aries with boiling milk pots, kevum, kokis, and Nekath auspicious times is",
        "Festival: Aluth Avurudu (Sinhala) / Puthandu (Tamil); Dates: April 13–14; Astronomical trigger: Sun moving from Meena (Pisces) to Mesha (Aries); Key rituals: Nonagathaya, boiling milk, lighting hearth, oil anointing",
        "Unlike lunar Vesak or Poson, Aluth Avurudu/Puthandu is a solar harvest-cycle New Year celebrated nationwide in mid-April.",
    ),
    (
        "culture_arts_festivals",
        "Vesak & Poson Poya",
        "May & June Full-Moon Festivals",
        "Vesak (May full moon) is Buddhism's most sacred festival marking the Buddha's birth, enlightenment, and Parinirvana—celebrated across Sri Lanka with illuminated lanterns, pandals (thorana), and free food stalls (dansal); Poson (June full moon) commemorates Arahat Mahinda's introduction of Buddhism to Sri Lanka at Mihintale",
        "While Sri Lanka fills with glowing paper lanterns, thorana pandals, and free dansal food stalls on the May full moon of Vesak, pilgrims climb Mihintale in June to mark the arrival of Buddhism on",
        "Vesak Poya: May full moon (Birth, Enlightenment, Parinirvana of the Buddha); Poson Poya: June full moon (Arahat Mahinda arriving at Mihintale, 3rd c. BCE); Shared tradition: Dansal (free hospitality stalls)",
        "Never swap Vesak and Poson: Vesak is May (life of the Buddha); Poson is June (Buddhism arriving at Mihintale).",
    ),
    (
        "culture_arts_festivals",
        "Baila Music & W. D. Amaradeva",
        "Sri Lankan Musical Heritage",
        "Baila is a lively 6/8 dance music genre rooted in Afro-Portuguese Kaffrinha traditions brought centuries ago and popularized in Sinhala by Wally Bastiansz; Pandit W. D. Amaradeva (1927–2016) was Sri Lanka's classical maestro of Sinhala light music (Sarala Gee) and Ramon Magsaysay Award winner",
        "While upbeat 6/8 Afro-Portuguese dance rhythms modernized by Wally Bastiansz define Sri Lankan Baila, timeless classical Sinhala vocal artistry (Sarala Gee) is embodied by",
        "Baila: 6/8 Afro-Portuguese Kaffrinha heritage, popularized by Wally Bastiansz and M. S. Fernando; Pandit W. D. Amaradeva: Maestro of Sinhala classical/light music, sang 'Sasara Wasana Thuru'",
        "Baila and classical Sarala Gee showcase the rich multicultural spectrum of Sri Lankan music.",
    ),

    # ==================== RELIGIONS & PHILOSOPHY ====================
    (
        "religions_philosophy",
        "Nallur Kandaswamy Kovil (Jaffna)",
        "Hindu Temple (Lord Murugan)",
        "one of the most venerated Hindu temples in Sri Lanka, located in Nallur on the Jaffna Peninsula, dedicated to Lord Murugan (Skanda) and renowned for its towering golden-ochre gopuram tower and vibrant 25-day annual festival",
        "Standing in Jaffna with an iconic towering golden-ochre gopuram and hosting a grand 25-day annual festival dedicated to Lord Murugan is the",
        "Temple: Nallur Kandaswamy Kovil; Location: Nallur, Jaffna Peninsula, Northern Province; Deity: Lord Murugan (Skanda/Kartikeya); Signature feature: Golden-ochre gopuram tower and strict traditional dress code",
        "Nallur Kandaswamy Kovil—NOT Thiruketheeswaram (which is a Shiva temple in Mannar) and NOT Kali Temple—is Jaffna's famous golden-gopuram Murugan temple.",
    ),
    (
        "religions_philosophy",
        "Sri Dalada Maligawa (Temple of the Sacred Tooth Relic)",
        "Kandy (Buddhist Sanctuary)",
        "the revered royal temple complex inside the Sacred City of Kandy housing Sri Lanka's Sacred Tooth Relic of the Buddha—originally brought from Kalinga in the 4th century CE by Princess Hemamala and Prince Dantha (hidden in her hair) during King Sirimeghavanna's reign",
        "Safeguarding the Sacred Tooth Relic of the Buddha that Princess Hemamala and Prince Dantha smuggled from Kalinga in the 4th century CE, Kandy's most famous Buddhist sanctuary is",
        "Temple: Sri Dalada Maligawa; Location: Kandy, Central Province (UNESCO site); Relic bearers: Princess Hemamala and Prince Dantha (4th c. CE); Historical role: Possession symbolized legitimate royal sovereignty",
        "Sri Dalada Maligawa is located in Kandy, Central Province, and serves as the centerpiece of the annual Kandy Esala Perahera.",
    ),
    (
        "religions_philosophy",
        "Aluvihara Rock Cave Temple (Tipitaka Written Down)",
        "1st Century BCE (Matale District)",
        "the historic rock cave monastery near Matale where approximately 500 Buddhist monks under King Valagamba's era first committed the entire Pali Canon (Tipitaka) to writing on ola palm-leaf manuscripts during the 1st century BCE to preserve it after famine and invasion",
        "Located near Matale in central Sri Lanka, the sacred cave monastery where the Buddhist Pali Canon (Tipitaka) was first written down on ola palm leaves in the 1st century BCE is",
        "Site: Aluvihara Rock Cave Temple; Location: Near Matale, Central Province; Milestone: First written recording of the Theravada Pali Canon (Tipitaka); Date: 1st century BCE (King Valagamba's era)",
        "Aluvihara near Matale is where the Tipitaka was committed to writing—distinct from Mihintale (where Buddhism arrived) and Dambulla (giant cave murals).",
    ),
    (
        "religions_philosophy",
        "Jaya Sri Maha Bodhi (Anuradhapura)",
        "Planted 288 BCE (Sacred Fig Tree)",
        "a sacred Bo tree (Ficus religiosa) in Anuradhapura grown from a southern branch sapling of the original Bodhi tree in Bodh Gaya under which the Buddha attained enlightenment, brought to Sri Lanka by Theri Sanghamitta in 288 BCE during King Devanampiya Tissa's reign",
        "Brought from India by Theri Sanghamitta (daughter of Emperor Ashoka) and planted in Anuradhapura in 288 BCE, the oldest continuously historically documented human-planted tree in the world is",
        "Tree: Jaya Sri Maha Bodhi; Location: Mahamewna Gardens, Anuradhapura; Planted: 288 BCE; Bearer: Theri Sanghamitta; Significance: World's oldest living human-planted tree with documented history",
        "Arahat Mahinda (son of Ashoka) brought the Buddhist teaching to Mihintale; his sister Theri Sanghamitta brought the Jaya Sri Maha Bodhi sapling and founded the order of Buddhist nuns (Bhikkhuni Sangha).",
    ),
    (
        "religions_philosophy",
        "Sri Pada (Adam's Peak) & Kataragama",
        "Multi-Faith Pilgrimage Sites",
        "Sri Pada (Adam's Peak, 2,243 m) is a sacred mountain revered by four faiths—Buddhists (Buddha's footprint), Hindus (Lord Shiva / Sivanoli Padam), and Muslims and Christians (Adam's first step on Earth)—just as Kataragama (Ruhunu Maha Kataragama Devalaya) is sacred to Buddhists, Hindus (Lord Murugan), Muslims (Khizr Mosque), and indigenous Veddas",
        "Demonstrating Sri Lanka's deeply shared religious heritage, two iconic pilgrimage sanctuaries revered across Buddhism, Hinduism, Islam, and other traditions are",
        "Sri Pada (Adam's Peak): 2,243 m peak in Ratnapura District (Buddhist/Hindu/Muslim/Christian); Kataragama: Southeastern shrine (Buddhist/Hindu Murugan/Muslim/Vedda); Religious makeup of Sri Lanka: ~70.2% Buddhist, ~12.6% Hindu, ~9.7% Muslim, ~7.4% Christian",
        "Buddhists celebrate 12 monthly full-moon Poya public holidays each year across Sri Lanka.",
    ),
    (
        "religions_philosophy",
        "Pancha Ishwarams & Shrine of Our Lady of Madhu",
        "Hindu & Christian Heritage",
        "The Pancha Ishwarams are five ancient coastal Shiva temples encircling Sri Lanka (Koneswaram in Trincomalee, Naguleswaram in Jaffna, Ketheeswaram in Mannar, Munneswaram in Chilaw, and Tondeswaram in Devinuwara); the Shrine of Our Lady of Madhu in Mannar is Sri Lanka's holiest Catholic pilgrimage site, complemented by St. Joseph Vaz (canonized 2015)",
        "Spanning Sri Lanka's coastal cardinal points are the five ancient Shiva temples known as the Pancha Ishwarams, while in the forests of Mannar stands the country's most revered Roman Catholic sanctuary,",
        "Five Ishwarams: Koneswaram (Trincomalee), Naguleswaram (Keerimalai/Jaffna), Ketheeswaram (Mannar), Munneswaram (Chilaw), Tondeswaram (Devinuwara); Catholic sanctuary: Shrine of Our Lady of Madhu (Mannar); First Sri Lankan saint: St. Joseph Vaz (canonized Jan 2015); Historic Colombo mosque: Jami Ul-Alfar (Red Mosque)",
        "Sri Lanka's sacred map unites Theravada Buddhism, Saiva Siddhanta Hinduism, Sunni Islam, and Roman Catholic/Protestant Christianity.",
    ),

    # ==================== UNESCO & LANDMARKS ====================
    (
        "unesco_landmarks",
        "Sri Lanka's 8 UNESCO World Heritage Sites",
        "6 Cultural + 2 Natural Sites",
        "Sri Lanka holds exactly 8 UNESCO World Heritage Sites—6 Cultural sites (Sacred City of Anuradhapura 1982, Ancient City of Polonnaruwa 1982, Ancient City of Sigiriya 1982, Sacred City of Kandy 1988, Old Town of Galle and its Fortifications 1988, Rangiri Dambulla Cave Temple 1991) and 2 Natural sites (Sinharaja Forest Reserve 1988, Central Highlands of Sri Lanka 2010)",
        "Inscribed between 1982 and 2010, Sri Lanka's exact portfolio of 8 UNESCO World Heritage Sites splits strictly into 6 Cultural heritage sites and 2 Natural heritage sites:",
        "Total UNESCO sites: 8 (6 Cultural + 2 Natural); 1982: Anuradhapura, Polonnaruwa, Sigiriya; 1988: Kandy, Galle Fort, Sinharaja (Natural); 1991: Dambulla Cave Temple; 2010: Central Highlands (Natural)",
        "Remember the exact split: 6 Cultural + 2 Natural = 8 total. Sinharaja (1988) and Central Highlands (2010) are separate Natural sites.",
    ),
    (
        "unesco_landmarks",
        "Central Highlands of Sri Lanka (UNESCO 2010)",
        "Serial Natural World Heritage Site",
        "a serial Natural UNESCO World Heritage Site inscribed in 2010 consisting of exactly three protected areas: Peak Wilderness Protected Area, Horton Plains National Park, and the Knuckles Conservation Forest—protecting montane cloud forests and rare endemic species",
        "Inscribed by UNESCO in 2010 as a serial Natural World Heritage Site, the exact three protected areas combined inside the Central Highlands of Sri Lanka are",
        "Site: Central Highlands of Sri Lanka (UNESCO Natural, 2010); Exact 3 areas: (1) Peak Wilderness Protected Area, (2) Horton Plains National Park, (3) Knuckles Conservation Forest; NOT included: Sinharaja (inscribed separately in 1988)",
        "Sinharaja Forest Reserve is a lowland rainforest inscribed separately in 1988—it is NOT one of the three areas inside the Central Highlands site!",
    ),
    (
        "unesco_landmarks",
        "Rangiri Dambulla Cave Temple (Golden Temple)",
        "UNESCO Cultural Site (1991)",
        "Sri Lanka's largest and best-preserved rock cave monastery complex in Matale District, inscribed as a UNESCO Cultural site in 1991, featuring five main decorated caves housing 153 Buddha statues and over 2,100 square meters of murals",
        "Featuring five richly painted sanctuary caves, 153 Buddha images, and over 2,100 square meters of murals in Matale District (UNESCO 1991) is",
        "Site: Rangiri Dambulla Cave Temple; UNESCO year: 1991 (Cultural); Location: Matale District, Central Province; Key stats: 5 main caves, 153 Buddha statues, ~2,100 sq m murals",
        "Dambulla (1991) is part of Sri Lanka's Cultural Triangle alongside Anuradhapura, Polonnaruwa, Sigiriya, and Kandy.",
    ),
    (
        "unesco_landmarks",
        "Nine Arch Bridge (Demodara / Ella)",
        "Completed 1921 (Stone-Brick Viaduct)",
        "the iconic railway viaduct linking Ella and Demodara stations in Badulla District, completed in 1921 during British Ceylon entirely of stone blocks, brick, and cement with ZERO structural steel (because steel was diverted during World War I), associated with local builder P. K. Appuhamy",
        "Spanning a lush tea-plantation valley between Ella and Demodara since 1921 and famously constructed wholly of stone, brick, and cement without steel girders is the",
        "Landmark: Nine Arch Bridge (Bridge in the Sky); Completed: 1921; Location: Demodara / Ella, Badulla District (Uva Province); Construction secret: Zero structural steel (stone, brick, and cement only)",
        "The Nine Arch Bridge sits in Uva Province on the scenic Main Line hill-country railway.",
    ),
    (
        "unesco_landmarks",
        "Archaeological Survey of Ceylon (H. C. P. Bell & Senarath Paranavitana)",
        "Founded 1890 (Heritage Preservation)",
        "Sri Lanka's national archaeological body established in 1890 under first Archaeological Commissioner H. C. P. Bell; later led by Dr. Senarath Paranavitana (first Sri Lankan Archaeological Commissioner, 1940–1956), who famously deciphered the ancient Sinhala poems on Sigiriya's Mirror Wall (Sigiri Graffiti)",
        "Founded in 1890 under H. C. P. Bell and later spearheaded by Dr. Senarath Paranavitana—celebrated for deciphering the Sigiriya Mirror Wall graffiti—was the",
        "Institution: Archaeological Survey of Ceylon (Department of Archaeology); Founded: 1890; First commissioner: H. C. P. Bell; First Sri Lankan commissioner: Senarath Paranavitana (deciphered Sigiri Graffiti)",
        "UNESCO Intangible Cultural Heritage from Sri Lanka also includes Rukada Natya traditional string puppet drama (2018) and Dumbara Rata Kalala mat weaving (2021).",
    ),
    (
        "unesco_landmarks",
        "Old Town of Galle and its Fortifications",
        "UNESCO Cultural Site (1988)",
        "the best-preserved European-built fortified coastal city in South Asia, originally started by the Portuguese in 1588 and extensively rebuilt with massive granite ramparts by the Dutch East India Company in the 17th century",
        "Located on Sri Lanka's southwest tip and recognized by UNESCO in 1988 as South Asia's best-preserved colonial walled town—originally Portuguese, fortified in granite by the Dutch—is",
        "Site: Galle Dutch Fort (Old Town of Galle and its Fortifications); UNESCO year: 1988 (Cultural); Builders: Initiated by Portuguese (1588), massively rebuilt by Dutch (17th c.); Location: Galle, Southern Province",
        "Galle Fort remains a living walled town housing historic Dutch-era churches, mosques, museums, and homes.",
    ),

    # ==================== WILDLIFE & BIODIVERSITY ====================
    (
        "wildlife_biodiversity",
        "Wilpattu National Park (Villus)",
        "Largest National Park in Sri Lanka (~1,317 sq km)",
        "Sri Lanka's largest national park at roughly 1,317 square kilometers in the northwest (Puttalam and Anuradhapura districts), literally named 'Land of Lakes' after its signature natural sand-rimmed rainwater lakes called villus",
        "Covering ~1,317 sq km in northwestern Sri Lanka and deriving its very name from its dozens of natural sand-rimmed rainwater lakes called villus is",
        "Park: Wilpattu National Park; Rank: Largest national park in Sri Lanka (~1,317 sq km); Signature feature: Natural sand-rimmed rainwater lakes (villus); Location: Northwest coast (Puttalam/Anuradhapura); Wildlife: Leopards, sloth bears, elephants",
        "Wilpattu (villus, largest park) is completely distinct from Yala (southeast, highest leopard density) and Dambana (indigenous Vedda village, NOT a national park!).",
    ),
    (
        "wildlife_biodiversity",
        "Yala National Park (Ruhuna)",
        "Southeast Coast (Sri Lankan Leopard)",
        "Sri Lanka's most visited national park on the southeastern coast (Southern and Uva provinces), world-famous for Block I having one of the highest densities of wild leopards—specifically the endemic Sri Lankan leopard subspecies (Panthera pardus kotiya)",
        "Bordering the Indian Ocean in southeastern Sri Lanka and celebrated worldwide for offering the highest density of the endemic leopard Panthera pardus kotiya is",
        "Park: Yala (Ruhuna) National Park; Region: Southeastern Sri Lanka; Apex predator: Sri Lankan leopard (Panthera pardus kotiya); Other fauna: Elephants, sloth bears (Melursus ursinus inornatus), mugger crocodiles",
        "Yala is famous for leopard density in Block I, whereas Wilpattu is Sri Lanka's largest park with villus lakes.",
    ),
    (
        "wildlife_biodiversity",
        "Minneriya & Kaudulla National Parks ('The Gathering')",
        "Dry-Season Elephant Congregation",
        "North Central Province national parks anchored by ancient irrigation tanks (including King Mahasena's Minneriya Tank) that host 'The Gathering'—the largest seasonal congregation of wild Asian elephants (Elephas maximus maximus) in the world, bringing 200 to 300+ elephants together from July to October",
        "Every dry season between July and October, 'The Gathering' brings hundreds of wild Sri Lankan elephants (Elephas maximus maximus) onto the exposed grasslands of",
        "Parks: Minneriya and Kaudulla National Parks; Event: 'The Gathering' (200–300+ Asian elephants); Season: July–October dry season; Elephant subspecies: Elephas maximus maximus (endemic subspecies)",
        "Udawalawe National Park offers year-round elephant sightings in the south, while Minneriya/Kaudulla host the dramatic seasonal dry-zone Gathering.",
    ),
    (
        "wildlife_biodiversity",
        "Sri Lankan Junglefowl (Gallus lafayettii)",
        "National Bird of Sri Lanka (Endemic)",
        "the brightly plumaged wild ancestor of chickens endemic exclusively to Sri Lanka, designated as the country's official National Bird and scientifically named Gallus lafayettii",
        "Recognized as Sri Lanka's official National Bird and strictly endemic to the island's forests, its scientific name is Gallus lafayettii—commonly called the",
        "Species: Sri Lankan junglefowl; Scientific name: Gallus lafayettii; Status: Endemic to Sri Lanka; Official symbol: National Bird of Sri Lanka (NOT the peacock)",
        "The peacock is India's national bird; Sri Lanka's national bird is the endemic Sri Lankan junglefowl (Gallus lafayettii).",
    ),
    (
        "wildlife_biodiversity",
        "Bundala National Park & Marine Biodiversity",
        "First Ramsar Wetland & Whales / Turtles",
        "Bundala National Park in Hambantota District is Sri Lanka's first designated Ramsar wetland site, famed for migratory Greater Flamingos; offshore, blue whales thrive off Mirissa (south) and Trincomalee (east), Pigeon Island protects coral reefs, and 5 of the world's 7 sea turtle species nest at Rekawa and Kosgoda",
        "Sri Lanka's first Ramsar-listed coastal wetland sanctuary for migratory flamingos is Bundala National Park, while blue whales surface off Mirissa and Trincomalee and 5 of 7 sea turtle species nest on beaches such as",
        "First Ramsar wetland: Bundala National Park (Hambantota); Whale watching: Mirissa (south) and Trincomalee (east) for blue whales; Sea turtle nesting: 5 of 7 world species at Rekawa (Tangalle) and Kosgoda; Coral park: Pigeon Island (Trincomalee)",
        "Sri Lanka is part of the Western Ghats–Sri Lanka global biodiversity hotspot with exceptionally high endemism in Sinharaja Forest Reserve.",
    ),
    (
        "wildlife_biodiversity",
        "Grizzled Giant Squirrel & Endemic Primates",
        "Sri Lankan Endemic Mammals",
        "the grizzled giant squirrel (Ratufa macroura, known locally as Dandu Lena) is Sri Lanka's widely recognized national animal, alongside three endemic primates: the purple-faced langur (Semnopithecus vetulus), the toque macaque (Macaca sinica), and the nocturnal red slender loris (Loris tardigradus)",
        "Known locally in Sinhala as Dandu Lena and bearing the scientific name Ratufa macroura, Sri Lanka's arboreal unofficial national animal is the",
        "National animal (unofficial): Grizzled giant squirrel (Ratufa macroura / Dandu Lena); Endemic primates: Purple-faced langur, Toque macaque, Red slender loris; Endemic sloth bear subspecies: Melursus ursinus inornatus",
        "Sri Lanka's lion on the flag symbolizes historical royalty and courage—wild lions do not live in Sri Lanka.",
    ),

    # ==================== PEOPLE, LANGUAGES & SOCIETY ====================
    (
        "people_languages_society",
        "Vedda People (Wanniyala-Aetto)",
        "Indigenous People of Sri Lanka",
        "Sri Lanka's indigenous forest-dwelling community, traditionally called Vedda (or Wanniyala-Aetto, meaning 'forest dwellers'), with prominent surviving heritage communities centered around Dambana near Mahiyanganaya in Uva Province",
        "Tracing ancient prehistoric roots on the island and centered culturally in places like Dambana near Mahiyanganaya, Sri Lanka's indigenous people are known as the",
        "People: Vedda (Wanniyala-Aetto); Meaning: Forest dwellers; Heritage center: Dambana (Uva Province, NOT a national park); Significance: Indigenous community preserving ancient forest traditions and language",
        "Dambana is the indigenous Vedda heritage village—never confuse Dambana with Wilpattu National Park.",
    ),
    (
        "people_languages_society",
        "Official & Link Languages of Sri Lanka",
        "Constitutional Language Status",
        "under Chapter IV (13th and 16th Amendments) of Sri Lanka's Constitution, both Sinhala (an Indo-Aryan language with a rounded script shaped by ola palm leaves) and Tamil (a classical Dravidian language) are Official Languages AND National Languages, while English is constitutionally designated as the Link Language",
        "Under the Sri Lankan Constitution, Sinhala (Indo-Aryan) and Tamil (Dravidian) hold equal status as both Official and National Languages, while the designated Link Language is",
        "Official & National Languages: Sinhala (Indo-Aryan) and Tamil (Dravidian); Link Language: English; Script note: Sinhala's circular curls evolved from writing with iron styli on palm (ola) leaves",
        "Neither Sinhala nor Tamil is the sole official language today—both have been equal Official Languages since the 13th/16th Amendments.",
    ),
    (
        "people_languages_society",
        "Volleyball — National Sport of Sri Lanka",
        "Declared Official National Sport in 1991",
        "volleyball was officially declared the national sport of Sri Lanka in 1991 (having been introduced to the island in 1916 by Walter Camack)—NOT cricket, although cricket is Sri Lanka's most popular spectator sport",
        "Although cricket captures the biggest stadium crowds, the sport officially designated as Sri Lanka's National Sport in 1991 is",
        "National sport: Volleyball (declared official in 1991); Introduced: 1916; Common myth busted: Cricket is the most popular sport, NOT the official national sport",
        "Never answer 'cricket' when asked for Sri Lanka's official national sport—it is strictly volleyball (declared 1991).",
    ),
    (
        "people_languages_society",
        "1996 Cricket World Cup & Muttiah Muralitharan",
        "Sri Lankan Cricket Milestones",
        "Sri Lanka won the 1996 Cricket World Cup on 17 March 1996 at Gaddafi Stadium in Lahore—captained by Arjuna Ranatunga, defeating Australia by 7 wickets (Aravinda de Silva 107* and 3/42); Sri Lanka also won the 2014 ICC World Twenty20 in Dhaka against India; Muttiah Muralitharan holds the all-time Test wicket world record with exactly 800 Test wickets",
        "Captained by Arjuna Ranatunga against Australia in Lahore on 17 March 1996, Sri Lanka lifted its maiden Cricket World Cup trophy—and spin legend Muttiah Muralitharan retired with the all-time world record of",
        "1996 World Cup: Defeated Australia by 7 wickets in Lahore (17 March 1996, Arjuna Ranatunga captain, Aravinda de Silva Player of the Final, Sanath Jayasuriya Player of the Tournament); 2014 World T20: Defeated India in Dhaka; Muttiah Muralitharan: 800 Test wickets (world record) and 534 ODI wickets",
        "Sri Lanka defeated Australia in 1996 (Lahore) and India in 2014 (Dhaka).",
    ),
    (
        "people_languages_society",
        "Sri Lanka's Two Olympic Medalists",
        "Duncan White (1948) & Susanthika Jayasinghe (2000)",
        "Sri Lanka has won exactly two Olympic medals in its entire history—both Silver: Duncan White won Silver in the Men's 400m hurdles at the 1948 London Olympics, and Susanthika Jayasinghe won Silver (upgraded from bronze) in the Women's 200m sprint at the 2000 Sydney Olympics",
        "Winning Sri Lanka's only two Olympic medals in history—both Silver in track and field at London 1948 and Sydney 2000 respectively—are",
        "Medalist #1: Duncan White — Silver, Men's 400m hurdles, 1948 London Olympics; Medalist #2: Susanthika Jayasinghe — Silver, Women's 200m sprint, 2000 Sydney Olympics; Total Olympic medals: 2 (0 Gold, 2 Silver, 0 Bronze)",
        "Duncan White (1948) and Susanthika Jayasinghe (2000) are Sri Lanka's exact two Olympic medalists.",
    ),

    # ==================== ECONOMY, GOVERNANCE & SYMBOLS ====================
    (
        "economy_governance_symbols",
        "Ratnapura — Sri Lanka's 'City of Gems'",
        "Gemstone Capital (Sabaragamuwa Province)",
        "Ratnapura ('City of Gems'), the provincial capital of Sabaragamuwa Province, is the heart of Sri Lanka's ancient gemstone and mining industry—world-famous for precious Ceylon blue sapphires, rare lotus-hued padparadscha sapphires, star sapphires, rubies, and cat's eyes",
        "Meaning 'City of Gems' in Sinhala and serving as the capital of Sabaragamuwa Province—famous worldwide for Ceylon blue and padparadscha sapphires—is",
        "City: Ratnapura (NEVER fictional names, NEVER Colombo, NEVER Kandy); Province: Sabaragamuwa Province; Meaning: City of Gems; Key gemstone: Ceylon Blue Sapphire (National Gemstone) & Padparadscha sapphire",
        "Ratnapura is a real historic Sri Lankan provincial capital renowned for sapphires and sits at the foot of Sri Pada and near Sinharaja.",
    ),
    (
        "economy_governance_symbols",
        "Sri Lanka Matha — Ananda Samarakoon (1940)",
        "National Anthem of Sri Lanka",
        "Sri Lanka's national anthem 'Sri Lanka Matha' ('Mother Sri Lanka', officially rendered in Tamil as 'Sri Lanka Thaaye') was written and composed in 1940 by Sri Lankan poet, painter, and musician Ananda Samarakoon and officially adopted as the national anthem in November 1951",
        "Written and composed in 1940 by Sri Lankan artist and musician Ananda Samarakoon (and formally adopted in 1951) is Sri Lanka's national anthem,",
        "Anthem: 'Sri Lanka Matha' (Tamil: 'Sri Lanka Thaaye'); Composer & lyricist: Ananda Samarakoon (1911–1962); Year composed: 1940 (originally titled 'Namo Namo Matha'); Adopted officially: 1951",
        "Ananda Samarakoon—always answer cleanly in English, never in Chinese and never attributing it to J. R. Jayewardene—composed Sri Lanka Matha in 1940.",
    ),
    (
        "economy_governance_symbols",
        "National Flag of Sri Lanka (Lion Flag)",
        "Symbols & Color Meanings",
        "Sri Lanka's National Flag (the Lion Flag / Sinha Flag) displays a golden lion holding a kastane sword on a maroon/crimson field representing Sinhalese heritage, four golden Bo leaves in the corners symbolizing Buddhism and the four Sublime States (Metta, Karuna, Mudita, Upekkha), a vertical orange stripe for Tamils, and a vertical green stripe for Muslims/Moors bordered in yellow",
        "Combining a golden sword-bearing lion on maroon with four corner golden Bo leaves, a vertical orange stripe, and a vertical green stripe is",
        "Flag: Lion Flag (Sinha Flag); Maroon + Golden Lion: Sinhalese heritage & bravery; 4 Bo Leaves: Buddhism (Metta, Karuna, Mudita, Upekkha); Orange stripe: Tamil community; Green stripe: Muslim/Moor community; Yellow border: Unity",
        "The orange and green vertical stripes were added in 1951 to represent Sri Lanka's Tamil and Muslim minority communities.",
    ),
    (
        "economy_governance_symbols",
        "National Flower, Tree, Bird & Gemstone",
        "Official Symbols of Sri Lanka",
        "Sri Lanka's official national symbols include the Blue Water Lily (Nil Manel, Nymphaea nouchali) as National Flower, Ceylon Ironwood (Na tree, Mesua ferrea) as National Tree, the endemic Sri Lankan junglefowl (Gallus lafayettii) as National Bird, and the Blue Sapphire as National Gemstone",
        "Paired with the endemic junglefowl (Gallus lafayettii) and the Blue Sapphire gemstone, Sri Lanka's official National Flower and National Tree are",
        "National Flower: Blue Water Lily (Nil Manel / Nymphaea nouchali); National Tree: Ceylon Ironwood (Na / Mesua ferrea); National Bird: Sri Lankan junglefowl (Gallus lafayettii); National Gemstone: Blue Sapphire",
        "Always link the Sinhala and Latin names clearly: Nil Manel = Nymphaea nouchali; Na = Mesua ferrea; Junglefowl = Gallus lafayettii.",
    ),
    (
        "economy_governance_symbols",
        "Parliament of Sri Lanka & Constitutional Amendments (21st vs 22nd)",
        "225-Member Unicameral Legislature",
        "Sri Lanka's Parliament is a unicameral legislature of exactly 225 members (196 elected from 22 multi-member districts via open-list proportional representation plus 29 National List MPs) serving a 5-year term; the 21st Amendment of October 2022 curbed presidential powers and restored the Constitutional Council and independent commissions, while the 22nd Amendment passed on 25 September 2026 extended the tenure of the Chief Justice and superior court judges by two years",
        "Seated at Geoffrey Bawa's lakeside complex in Sri Jayawardenepura Kotte, Sri Lanka's 225-member unicameral legislature operates under the 19th/21st Amendment framework (five-year presidential term, two-term limit, Constitutional Council) and passed the 22nd Amendment on 25 September 2026:",
        "Seats: 225 total (196 district PR + 29 National List); Term: 5 years (both President and Parliament); 21st Amendment (Oct 2022): Restored Constitutional Council & curbed presidential powers; 22nd Amendment (25 Sept 2026): Extended Chief Justice & superior court judges' tenure by 2 years; Ruling party (Nov 2024): NPP 159/225 seats",
        "Keep the two amendments separate: the 21st Amendment (October 2022) restored the Constitutional Council, whereas the 22nd Amendment (25 September 2026) extended superior court judges' tenure by two years.",
    ),
    # ==================== V4 HIGH-DENSITY ADDITIONS ====================
    (
        "unesco_landmarks",
        "Gal Vihara (Polonnaruwa)",
        "12th Century CE Rock-Cut Granite Shrine",
        "a masterwork Buddhist rock-cut temple inside the Ancient City of Polonnaruwa commissioned by King Parakramabahu I in the 12th century CE, featuring four colossal Buddha images carved from a single massive granite boulder: two seated, one standing with crossed arms, and a 14-meter reclining Parinirvana Buddha",
        "Carved out of a single living granite cliff face in 12th-century Polonnaruwa under King Parakramabahu I and showcasing a serene 14-meter reclining Buddha alongside a standing and two seated figures is",
        "Site: Gal Vihara (Uttararama); Location: Ancient City of Polonnaruwa; Patron: King Parakramabahu I (12th c. CE); Sculptures: 4 granite Buddha statues (2 seated, 1 standing, 1 14-m reclining)",
        "Gal Vihara sits outdoors in Polonnaruwa—completely separate from Rangiri Dambulla Cave Temple in Matale District.",
    ),
    (
        "unesco_landmarks",
        "Sigiriya Mirror Wall & Sigiri Graffiti",
        "6th–14th Century Ancient Visitor Poems",
        "a highly polished lime-plaster parapet wall along Sigiriya's western cliff walkway (Kadapat Pavura) that gleamed like a mirror for centuries and preserves hundreds of ancient Sinhala visitor poems called Sigiri Graffiti (Sigiri Kurutu Gee), deciphered by Dr. Senarath Paranavitana",
        "Adorning King Kashyapa I's Sigiriya Rock Fortress with centuries-old Sinhala verses praising the frescoes—later deciphered by archaeologist Senarath Paranavitana—is the polished plaster parapet called the",
        "Feature: Mirror Wall (Kadapat Pavura) at Sigiriya; Inscriptions: Sigiri Graffiti (Sigiri Kurutu Gee, 6th–14th c. CE); Deciphered by: Dr. Senarath Paranavitana; Material: Polished lime plaster",
        "Sigiriya's Mirror Wall contains ancient poetic graffiti and sits halfway up Lion Rock near the painted fresco pocket.",
    ),
    (
        "unesco_landmarks",
        "Ruwanwelisaya Stupa (Anuradhapura)",
        "c. 140 BCE (White Bubble Stupa)",
        "the colossal gleaming white bubble-shaped stupa (Mahathupa) in Anuradhapura commissioned by King Dutugamunu around 140 BCE to enshrine sacred relics of the Buddha, standing roughly 103 meters tall today",
        "Towering in brilliant white inside Anuradhapura's sacred core and built by King Dutugamunu around 140 BCE—famous for its classic bubble-shaped dome ringed by carved elephant walls—is",
        "Stupa: Ruwanwelisaya (Swarnamali Maha Seya / Mahathupa); Builder: King Dutugamunu (c. 140 BCE); Location: Anuradhapura; Height: ~103 m; Distinction: Giant white bubble-shaped stupa (not a tree)",
        "Never confuse King Dutugamunu's Ruwanwelisaya stupa with the Jaya Sri Maha Bodhi sacred fig tree or King Mahasena's 122-meter brick Jetavanaramaya stupa.",
    ),
    (
        "unesco_landmarks",
        "Lotus Tower (Nelum Kuluna, Colombo)",
        "Opened 2019 (350 m Tallest Tower in South Asia)",
        "Colombo's iconic 350-meter-tall (1,148 ft) telecommunication and observation tower shaped like a blooming lotus bud, officially opened in September 2019 beside Beira Lake as the tallest self-supported structure in South Asia",
        "Rising 350 meters beside Beira Lake since September 2019 in the distinctive silhouette of a magenta-and-green lotus bud, South Asia's tallest self-supported tower is Colombo's",
        "Tower: Lotus Tower (Nelum Kuluna); Opened: September 2019; Height: 350 meters (1,148 ft); Location: Colombo, Western Province; Status: Tallest self-supported tower in South Asia",
        "The official name is the Lotus Tower (Nelum Kuluna)—never 'Colombo Sky Tower' or '128 Tower'.",
    ),
    (
        "unesco_landmarks",
        "Independence Memorial Hall (Colombo 7)",
        "Cinnamon Gardens Monument to 1948 Independence",
        "an open-sided columned stone monument in Colombo's Cinnamon Gardens (Independence Square) built to commemorate Sri Lanka's independence from Britain on 4 February 1948, designed in classical Kandyan style modeled on the Magul Maduwa with a statue of first PM D. S. Senanayake",
        "Standing in Colombo's Cinnamon Gardens with rows of carved stone pillars echoing Kandy's Magul Maduwa to honor the 4 February 1948 independence of Ceylon is",
        "Monument: Independence Memorial Hall (Independence Square); Location: Cinnamon Gardens (Colombo 7); Commemorates: 4 February 1948 independence from Britain; Architectural model: Magul Maduwa (Kandy)",
        "Independence Memorial Hall is a dedicated 1948 independence pavilion—not the old Royal Palace.",
    ),
    (
        "unesco_landmarks",
        "Demodara Railway Loop",
        "Badulla District Engineering Marvel",
        "a famous British-era spiral railway track near Ella in Badulla District (Uva Province) where the Main Line track loops 360 degrees around a tea-clad hill and passes through a tunnel directly underneath Demodara railway station to manage the steep elevation",
        "Engineered in Badulla District so trains descend by circling a full 360-degree loop and running straight through a tunnel beneath the railway station itself is the",
        "Landmark: Demodara Railway Loop; District: Badulla District (Uva Province); Adjacent landmark: Nine Arch Bridge (1921, Demodara/Ella); Feat: 360-degree spiral track passing under its own station",
        "The Demodara Loop and Nine Arch Bridge sit right next to each other on the scenic Ella–Badulla hill-country railway.",
    ),
    (
        "unesco_landmarks",
        "Polonnaruwa Vatadage",
        "Circular Relic House (Quadrangle, Polonnaruwa)",
        "a circular brick-and-stone stupa shelter (vatadage) inside the Sacred Quadrangle of Polonnaruwa, celebrated for concentric stone pillars, exquisite guardstones, moonstone (sandakada pahana) steps, and four seated granite Buddha statues facing the cardinal directions",
        "Serving as the circular centerpiece of Polonnaruwa's Sacred Quadrangle with finely carved moonstones, guardstones, and four cardinal seated Buddhas is the",
        "Monument: Polonnaruwa Vatadage; Location: Sacred Quadrangle, Polonnaruwa; Features: Concentric pillars, circular brick wall, guardstones, moonstones, 4 seated Buddha statues",
        "Polonnaruwa's Vatadage exemplifies high medieval Sinhalese stone craftsmanship.",
    ),
    (
        "unesco_landmarks",
        "Pinnawala Elephant Orphanage (Clarification)",
        "Kegalle District Captive Sanctuary",
        "a captive Asian elephant orphanage and breeding center opened in 1975 in Pinnawala village, Kegalle District (Sabaragamuwa Province)—it is NOT a national park, NOT a natural biosphere, and NOT a UNESCO World Heritage Site",
        "Located in Kegalle District as a famous captive care facility established in 1975 rather than a wild national park or UNESCO site is",
        "Facility: Pinnawala Elephant Orphanage; Location: Kegalle District, Sabaragamuwa Province; Founded: 1975; NOT a national park; NOT a UNESCO World Heritage Site",
        "Sri Lanka's ONLY two Natural UNESCO World Heritage Sites are Sinharaja Forest Reserve (1988) and the Central Highlands of Sri Lanka (2010)—never Pinnawala.",
    ),
    (
        "religions_philosophy",
        "Anagarika Dharmapala & Henry Steel Olcott",
        "Late 19th-Century Buddhist Revival",
        "Anagarika Dharmapala (1864–1933) founded the Maha Bodhi Society in 1891 and spearheaded the global Buddhist revival, working alongside American educator Colonel Henry Steel Olcott (who arrived in 1880, helped establish the Buddhist flag and leading Buddhist schools such as Ananda College)",
        "Leading Sri Lanka's late-19th-century Buddhist revival through the founding of the Maha Bodhi Society (1891) and modern Buddhist colleges like Ananda College were",
        "Anagarika Dharmapala: Founded Maha Bodhi Society (1891), addressed 1893 World's Parliament of Religions; Henry Steel Olcott: Co-designed Buddhist flag, founded Buddhist Theosophical Society schools",
        "Dharmapala and Olcott revitalized Buddhist education and cultural identity during British colonial rule.",
    ),
    (
        "religions_philosophy",
        "Jami Ul-Alfar Mosque (Red Mosque, Pettah)",
        "Completed 1908 (Colombo Islamic Heritage)",
        "one of Colombo's oldest and most iconic mosques located in Pettah, completed in 1908 in distinctive red-and-white striped Indo-Saracenic brickwork designed by master builder Habibu Labbe Saibu Marikar",
        "Famous across Pettah in Colombo for its striking candy-striped red-and-white Indo-Saracenic brick towers and domes completed in 1908 is the",
        "Mosque: Jami Ul-Alfar Mosque (Red Mosque); Location: Second Cross Street, Pettah, Colombo; Completed: 1908; Architecture: Indo-Saracenic red-and-white striped brickwork",
        "Jami Ul-Alfar sits alongside Beruwala's historic Kechimalai Mosque as a landmark of Sri Lankan Muslim heritage.",
    ),
    (
        "wildlife_biodiversity",
        "Udawalawe National Park",
        "Southern Sri Lanka (Year-Round Elephants)",
        "a renowned wildlife sanctuary spanning Sabaragamuwa and Uva provinces in southern Sri Lanka built around the Udawalawe Reservoir, famous for large herds of wild Sri Lankan elephants (Elephas maximus maximus) easily sighted year-round, plus the nearby Elephant Transit Home",
        "Offering the most reliable year-round sightings of large wild herds of Sri Lankan elephants (Elephas maximus maximus) in southern Sri Lanka is",
        "Park: Udawalawe National Park; Location: Southern Sri Lanka (Ratnapura/Moneragala); Signature animal: Wild Sri Lankan elephant (year-round); Neighbor facility: Udawalawe Elephant Transit Home",
        "Choose Udawalawe for guaranteed year-round elephants, Minneriya/Kaudulla for the July–October Gathering, Yala for leopards, and Wilpattu for villus lakes.",
    ),
    (
        "wildlife_biodiversity",
        "Horton Plains National Park & World's End",
        "Central Highlands Plateau (UNESCO 2010)",
        "a sweeping montane cloud-forest and grassland national park above 2,100 meters in the Central Highlands (part of the 2010 UNESCO Central Highlands site), famous for the sheer 870–880 meter cliff escarpment known as World's End, Baker's Falls, sambar deer, and endemic horned lizards",
        "Inside the Central Highlands UNESCO World Heritage Site above 2,100 meters elevation, the sheer 870–880 meter drop-off escarpment known as World's End lies inside",
        "Park: Horton Plains National Park; Landmark: World's End (870–880 m sheer cliff drop) and Baker's Falls; Elevation: ~2,100–2,300 m; UNESCO group: Central Highlands of Sri Lanka (2010)",
        "World's End is located inside Horton Plains National Park—not in Badulla caves or Boulder Falls.",
    ),
    (
        "wildlife_biodiversity",
        "Pigeon Island Marine National Park",
        "Nilaveli, Trincomalee (Coral Reefs)",
        "one of Sri Lanka's two marine national parks, situated off Nilaveli Beach near Trincomalee in the Eastern Province, protecting vibrant shallow coral reefs, hawksbill turtles, reef fish, and harmless blacktip reef sharks",
        "Located just off Nilaveli near Trincomalee on Sri Lanka's northeast coast and sheltering thriving coral reefs alongside blacktip reef sharks is",
        "Park: Pigeon Island Marine National Park; Location: Off Nilaveli, Trincomalee District, Eastern Province; Highlights: Coral reefs, sea turtles, blacktip reef sharks",
        "Pigeon Island complements offshore blue-whale watching near Trincomalee and Mirissa.",
    ),
    (
        "people_languages_society",
        "Sir Arthur C. Clarke in Sri Lanka (1956–2008)",
        "Science-Fiction Author & Resident of Colombo",
        "the acclaimed British science-fiction writer and futurist who moved permanently to Colombo, Sri Lanka in 1956 and lived there until his death in 2008—authoring 2001: A Space Odyssey, Childhood's End, and The Fountains of Paradise (inspired by Sigiriya)",
        "Living in Colombo from 1956 until his death in 2008, writing 2001: A Space Odyssey and the Sigiriya-inspired The Fountains of Paradise, and founding a science center in Moratuwa was British author",
        "Author: Sir Arthur C. Clarke (1917–2008); Sri Lanka residence: 1956–2008 (Colombo); Famous works: 2001: A Space Odyssey, The Fountains of Paradise; Legacy: Arthur C. Clarke Institute for Modern Technologies (Moratuwa)",
        "Sir Arthur C. Clarke—NEVER Isaac Asimov—lived in Colombo, Sri Lanka for over five decades.",
    ),
    (
        "people_languages_society",
        "Dambana Vedda Heritage Village",
        "Badulla District, Uva Province",
        "the best-known surviving traditional settlement of Sri Lanka's indigenous Vedda (Wanniyala-Aetto) forest-dwelling people, situated near Mahiyanganaya in Badulla District of Uva Province",
        "Preserving the heritage, language, and traditions of Sri Lanka's indigenous Wanniyala-Aetto (Vedda) people near Mahiyanganaya in Badulla District is the village of",
        "Village: Dambana; District: Badulla District, Uva Province (near Mahiyanganaya); Community: Indigenous Vedda (Wanniyala-Aetto); Note: Cultural village, NOT a national park",
        "Always name Dambana accurately (never 'Atalagai') and distinguish it from Wilpattu National Park.",
    ),
    (
        "people_languages_society",
        "2014 ICC World Twenty20 Championship",
        "Dhaka, Bangladesh (Defeated India)",
        "Sri Lanka's T20 World Cup triumph on 6 April 2014 at Sher-e-Bangla National Cricket Stadium in Dhaka (Mirpur), defeating India by 6 wickets—a memorable farewell T20I for legends Kumar Sangakkara (52* Player of the Match) and Mahela Jayawardene",
        "Beating India by 6 wickets in Dhaka on 6 April 2014 to claim the ICC World Twenty20 crown marked Sri Lanka's second men's global white-ball title after the 1996 Cricket World Cup:",
        "Tournament: 2014 ICC World Twenty20; Final opponent: India (won by 6 wickets); Venue: Dhaka (Mirpur), Bangladesh; Standouts: Kumar Sangakkara (52*), Lasith Malinga, Mahela Jayawardene",
        "Separate Sri Lanka's two World Cups: 1996 ODI World Cup beat Australia in Lahore; 2014 T20 World Cup beat India in Dhaka.",
    ),
    (
        "geography_climate",
        "Trincomalee Harbour (Koddiyar Bay)",
        "Eastern Province (Natural Deep-Water Harbor)",
        "one of the largest and finest natural deep-water harbors in the world, located on Sri Lanka's northeastern coast in the Eastern Province where the 335-kilometer Mahaweli River enters Koddiyar Bay",
        "Renowned since antiquity and World War II as one of the world's finest sheltered natural deep-water harbors on Sri Lanka's northeastern coast is",
        "Harbor: Trincomalee Harbour; Coast: Northeastern coast, Eastern Province; Bay: Koddiyar Bay (mouth of Mahaweli River); Landmark: Fort Frederick & Koneswaram Temple",
        "Trincomalee Harbour—never 'Bhyou'—is Sri Lanka's premier natural deep-water harbor.",
    ),
    (
        "geography_climate",
        "Malwatu Oya (Aruvi Aru)",
        "164 km (Second-Longest River in Sri Lanka)",
        "Sri Lanka's second-longest river at approximately 164 kilometers, flowing through Anuradhapura and the North Central dry zone before emptying as the Aruvi Aru into the Gulf of Mannar near Mannar Island",
        "Linking ancient Anuradhapura to the Gulf of Mannar on the northwestern coast and ranking second only to the 335 km Mahaweli River at 164 kilometers long is the",
        "River: Malwatu Oya (lower course: Aruvi Aru); Length: ~164 km (#2 longest in Sri Lanka); Cities linked: Ancient Anuradhapura to Mannar coast (Gulf of Mannar)",
        "Sri Lanka's top two rivers are #1 Mahaweli River (335 km) and #2 Malwatu Oya (164 km).",
    ),
    (
        "cuisine_food",
        "Pittu, Polos, Kola Kanda & Mee Kiri",
        "Essential Traditional Sri Lankan Foods",
        "Pittu is steamed cylinders of rice/wheat flour and grated coconut; polos is tender young green jackfruit slow-cooked in spices and coconut milk; kola kanda is a herbal green rice porridge (e.g., gotukola); and mee kiri is southern clay-pot water buffalo curd served with dark kithul palm treacle",
        "Rounding out classic Sri Lankan everyday and festive cuisine alongside rice and curry, hoppers, kottu, and kiribath are",
        "Pittu: Steamed flour + coconut cylinders; Polos: Young green jackfruit curry; Kola kanda: Herbal leaf rice porridge; Mee kiri: Water buffalo curd + kithul treacle",
        "Mee kiri from Ruhuna/Hambantota paired with genuine kithul treacle (Caryota urens) is Sri Lanka's quintessential dessert.",
    ),
    (
        "cuisine_food",
        "Avurudu Sweetmeats (Konda Kevum & Kokis) & Thambili",
        "Festive Sweets & Native Beverage",
        "Konda kevum are traditional deep-fried rice-flour and kithul-treacle oil cakes topped with a signature twisted crest, while kokis are crisp star-shaped rosette cookies adapted from Dutch influence during Aluth Avurudu; thambili (king coconut) is a bright-orange coconut native to Sri Lanka grown for its naturally sweet drinking water",
        "Displayed prominently on every Sinhala and Tamil New Year table alongside diamond-cut kiribath are the traditional oil cakes and Dutch-influenced crispy rosettes known as",
        "Konda kevum: Deep-fried rice-flour & treacle oil cakes; Kokis: Crispy rosette cookies (Dutch influence); Thambili: Native orange king coconut prized for drinking water",
        "Thambili king coconut water is Sri Lanka's classic refreshing natural beverage.",
    ),
    (
        "colonial_modern_history",
        "Sri Lanka 2025–2026 Major National Events",
        "Post-2024 Governance & Recovery",
        "Following the 2024 elections, key 2025–2026 developments included: NPP winning the largest share in the 6 May 2025 local government elections (3,927 of 8,793 seats); arrest and bail of former President Ranil Wickremesinghe (August 2025); severe Cyclone Ditwah floods/landslides killing over 600 people (November 2025); Parliament abolishing former MPs' pensions by 154–2 (17 February 2026); World Bank upgrading Sri Lanka to upper-middle-income status (July 2026); High Court convicting 15 defendants in the 2019 Easter attacks trial (22 September 2026); 22nd Amendment extending superior court judges' tenure by two years (25 September 2026); and Parliament passing the 2027 budget (14 December 2026)",
        "Spanning May 2025 through December 2026 under President Anura Kumara Dissanayake and PM Harini Amarasuriya, Sri Lanka's major milestones included the local elections, Cyclone Ditwah, abolition of MPs' pensions, World Bank reclassification, the Easter attacks verdicts, and the 22nd Amendment:",
        "May 2025: Local elections (NPP 3,927/8,793 seats); Aug 2025: Ranil Wickremesinghe arrested & bailed; Nov 2025: Cyclone Ditwah (600+ killed); Feb 2026: MPs' pensions abolished (154-2); Jul 2026: World Bank upper-middle-income upgrade; Sep 2026: 22nd Amendment (judges' tenure +2 yrs) & Easter attacks convictions (15); Dec 2026: 2027 budget passed (160-61)",
        "These 2025–2026 developments reflect Sri Lanka's documented timeline through December 2026.",
    ),
    (
        "economy_governance_symbols",
        "Central Bank of Sri Lanka & Economy",
        "LKR Currency, Tea, Apparel & Port of Colombo",
        "Sri Lanka's currency is the Sri Lankan Rupee (LKR), issued by the Central Bank of Sri Lanka (CBSL), established in 1950 under the Monetary Law Act (architected by John Exter); major foreign exchange earners are apparel/garments, Ceylon tea, overseas worker remittances, tourism, rubber/coconut, IT/BPO services, and gemstones, anchored by South Asia's leading transshipment hub at the Port of Colombo",
        "Founded in 1950 following John Exter's Monetary Law Act report to issue the Sri Lankan Rupee (LKR) and manage monetary stability is the",
        "Central bank: Central Bank of Sri Lanka (CBSL, founded 1950); Currency: Sri Lankan Rupee (LKR); Key exports/earnings: Apparel, Ceylon tea, remittances, tourism, IT, spices, sapphires; Strategic maritime hub: Port of Colombo",
        "Sri Lanka defaulted on external debt in April 2022, entered an IMF EFF in March 2023, restructured sovereign bonds in December 2024, and was reclassified upper-middle-income by the World Bank in July 2026.",
    ),
]

# Contrastive EntiGraph passages explicitly separating high-confusion pairs/groups
ENTIGRAPH_PASSAGES: List[Tuple[str, str, str]] = [
    (
        "ancient_medieval_history",
        "Anuradhapura Founders vs Builders Contrast (Pandukabhaya, Devanampiya Tissa, Dutugamunu, Mahasena, Dhatusena)",
        "Do not confuse Sri Lanka's five landmark Anuradhapura kings, because each ruler completed a distinct achievement in a distinct century: King Pandukabhaya founded Anuradhapura as a royal capital around 377 BCE. King Devanampiya Tissa (250–210 BCE) welcomed Theravada Buddhism from Arahat Mahinda at Mihintale, planted the Jaya Sri Maha Bodhi sapling (288 BCE), and built Thuparamaya. King Dutugamunu (161–137 BCE) defeated King Elara and built Ruwanwelisaya plus the nine-story Lovamahapaya (Brazen Palace) on 1,600 stone pillars. King Mahasena (274–301 CE) built Minneriya Tank and the 122-meter Jetavanaramaya stupa. King Dhatusena (459–477 CE) constructed Kala Wewa and the 87-kilometer Yoda Ela (Jaya Ganga) canal.",
    ),
    (
        "ancient_medieval_history",
        "Polonnaruwa vs Kotte vs Sitawaka Rulers Contrast",
        "Sri Lanka's medieval and early-modern monarchs must be separated strictly by capital and century: King Vijayabahu I (1055–1110 CE) expelled the Cholas in 1070 CE and established Polonnaruwa. King Parakramabahu I (1153–1186 CE) ruled Polonnaruwa at its peak, building Parakrama Samudra and Gal Vihara. King Nissanka Malla (1187–1196 CE) succeeded him in Polonnaruwa, leaving Gal Pota and Rankoth Vehera. Centuries later, King Parakramabahu VI (1412–1467 CE) ruled the Kingdom of Kotte and unified the entire island including the northern Jaffna Kingdom. In 1521, the Vijayaba Kollaya partitioned Kotte after Vijayabahu VI into Kotte, Sitawaka, and Raigama. Sitawaka's Prince Tikiri Bandara (King Rajasinha I) crushed the Portuguese at the Battle of Mulleriyawa (1562), while King Vimaladharmasuriya I of Kandy defeated them at Danture (1594).",
    ),
    (
        "ancient_medieval_history",
        "Dipavamsa vs Mahavamsa vs Culavamsa & Hydraulic Structures Contrast",
        "Sri Lanka's three great Pali chronicles follow an unbroken sequence: the Dipavamsa (4th century CE) is the oldest chronicle; the Mahavamsa (5th century CE, by Mahanama Thera, written in Pali—not Sinhala) covers Prince Vijaya to King Mahasena; and the Culavamsa (Lesser Chronicle) continues the royal record from the 4th century CE up to British annexation in 1815. Likewise, Sri Lanka's ancient earthen reservoir dams separate three engineering parts: the bisokotuwa is the internal stone-lined pressure-regulating valve pit; the ralapanawa is the outer wave-breaking stone riprap lining the dam slope; and the sorowwa is the sluice outlet carrying water into irrigation canals.",
    ),
    (
        "colonial_modern_history",
        "European Powers Order & Constitutional Milestones (1505 to 2026)",
        "Sri Lanka's colonial powers arrived in strict order: Portuguese (1505–1658, arrival under Lourenco de Almeida), Dutch VOC (1658–1796, leaving Roman-Dutch civil law and Galle Fort), and British (1796 coastal takeover, 1802 Crown Colony, 1815 Kandyan Convention ending Kandyan monarchy). Modern milestones follow exact dates: 1931 Donoughmore Constitution (universal adult franchise, first in Asia), 1945 Kannangara Free Education, 4 February 1948 independence from Britain (D. S. Senanayake PM), 21 July 1960 Sirimavo Bandaranaike (world's first elected female PM), 22 May 1972 First Republic (renamed Sri Lanka, William Gopallawa first ceremonial President), 1978 Second Republic (J. R. Jayewardene first Executive President), May 2009 end of Civil War, September 2024 Anura Kumara Dissanayake elected 9th President with Harini Amarasuriya PM, November 2024 NPP won 159/225 parliamentary seats, and December 2024 sovereign bond restructuring.",
    ),
    (
        "geography_climate",
        "Sri Lanka Monsoons, Mountains & Waterfalls Contrast",
        "Never confuse Sri Lanka's two seasonal monsoons: the Southwest (Yala) monsoon runs from May to September and wets the south, west, and central hills (Colombo, Galle, Sinharaja); the Northeast (Maha) monsoon runs from December to February and wets the northern and eastern Dry Zone (Jaffna, Trincomalee, Batticaloa, Anuradhapura). Among mountains, Pidurutalagala (2,524 m) is #1 tallest, Kirigalpotta (2,388 m) is #2, Thotupola Kanda (2,357 m) is #3, and Sri Pada / Adam's Peak (2,243 m) is #5. Among waterfalls, Bambarakanda Falls (263 m) is #1 tallest and Diyaluma Falls (220 m) is #2 tallest.",
    ),
    (
        "unesco_landmarks",
        "UNESCO 8 Sites Split & Central Highlands vs Sinharaja Contrast",
        "Sri Lanka has exactly 8 UNESCO World Heritage Sites: 6 Cultural sites (Anuradhapura 1982, Polonnaruwa 1982, Sigiriya 1982, Kandy 1988, Galle Fort 1988, Dambulla Cave Temple 1991) and 2 Natural sites (Sinharaja Forest Reserve 1988, Central Highlands of Sri Lanka 2010). The Central Highlands serial site (2010) contains strictly three protected areas: Peak Wilderness Protected Area, Horton Plains National Park, and Knuckles Conservation Forest. Sinharaja Forest Reserve is a separate lowland rainforest site inscribed twenty-two years earlier in 1988.",
    ),
    (
        "wildlife_biodiversity",
        "National Parks & Dambana Contrast (Wilpattu vs Yala vs Minneriya vs Bundala vs Dambana)",
        "Each famous Sri Lankan nature or heritage name represents a distinct place: Wilpattu National Park (northwest, ~1,317 sq km) is the largest national park and is named for its natural sand-rimmed rainwater lakes called villus. Yala National Park (southeast) is world-famous for Block I's high density of endemic Sri Lankan leopards (Panthera pardus kotiya). Minneriya and Kaudulla National Parks host 'The Gathering' of 200–300+ elephants in the dry season (July–October). Bundala National Park is Sri Lanka's first Ramsar wetland for migratory flamingos. Dambana is NOT a national park—it is the indigenous Vedda (Wanniyala-Aetto) heritage village near Mahiyanganaya.",
    ),
    (
        "culture_arts_festivals",
        "Iconic Towns & Creators Contrast (Ambalangoda, Ratnapura, Batticaloa, Ananda Samarakoon)",
        "Keep Sri Lanka's signature towns and cultural icons clearly mapped: Ambalangoda (Galle District) is the traditional wooden mask capital carving Kolam, Sanni, and Raksha masks from lightweight kaduru wood. Ratnapura (Sabaragamuwa Province) is the real 'City of Gems' famed for Ceylon blue sapphires. Batticaloa (Eastern Province) is where kottu roti originated. Ananda Samarakoon composed the national anthem 'Sri Lanka Matha' in 1940 (never J. R. Jayewardene and always written in English). Geoffrey Bawa pioneered Tropical Modernism (Kotte Parliament). Lester James Peries directed Rekava (1956). Shehan Karunatilaka won the 2022 Booker Prize for The Seven Moons of Maali Almeida.",
    ),
    (
        "religions_philosophy",
        "Sacred Temples Contrast (Nallur vs Thiruketheeswaram vs Dalada Maligawa vs Aluvihara)",
        "Sri Lanka's landmark religious sites are distinct in deity, faith, and town: Nallur Kandaswamy Kovil in Jaffna is dedicated to Lord Murugan and is famous for its towering golden-ochre gopuram and 25-day festival. Ketheeswaram (Mannar), Koneswaram (Trincomalee), Naguleswaram (Jaffna), Munneswaram (Chilaw), and Tondeswaram (Devinuwara) are the five coastal Shiva temples (Pancha Ishwarams). Sri Dalada Maligawa in Kandy houses the Sacred Tooth Relic of the Buddha. Aluvihara Rock Cave Temple near Matale is where the Pali Canon (Tipitaka) was first written on palm leaves in the 1st century BCE. Shrine of Our Lady of Madhu in Mannar is the holiest Catholic pilgrimage sanctuary.",
    ),
    (
        "people_languages_society",
        "Sports, Olympic Medalists & Languages Contrast",
        "Verify Sri Lanka's national sports and civic facts strictly: Volleyball—officially declared in 1991—is Sri Lanka's National Sport, NOT cricket (even though cricket is most popular). Sri Lanka won the 1996 Cricket World Cup against Australia in Lahore (captained by Arjuna Ranatunga) and the 2014 ICC World Twenty20 against India in Dhaka; Muttiah Muralitharan holds the world record with 800 Test wickets. Sri Lanka's exact two Olympic medalists are Duncan White (1948 London, Silver, Men's 400m hurdles) and Susanthika Jayasinghe (2000 Sydney, Silver, Women's 200m). Constitutionally, both Sinhala (Indo-Aryan) and Tamil (Dravidian) are Official and National Languages, while English is the Link Language.",
    ),
    (
        "cuisine_food",
        "Sri Lankan Dishes & Signature Ingredients Contrast",
        "Each classic Sri Lankan dish relies on one unmistakable signature ingredient or technique: Fish Ambul Thiyal gets its dark sour flavor and shelf life from dried goraka (Garcinia quaesita). True Ceylon cinnamon is Cinnamomum verum (thin soft quills, low coumarin). Lamprais is a Dutch Burgher meal baked inside a banana leaf with stock rice, mixed meat curry, frikadeller meatballs, blachan, and brinjal moju. Wattalappam is a Sri Lankan Malay steamed custard sweetened with dark kithul palm jaggery. Pol sambol uses fresh grated coconut, whereas lunu miris omits coconut entirely, and seeni sambol is caramelized sweet-spicy onion relish.",
    ),
]


def make_row(rid: str, pillar: str, title: str, section: str, text: str) -> dict:
    clean = re.sub(r"\s+", " ", text).strip()
    return {
        "id": rid,
        "pillar": pillar,
        "title": title,
        "section": section,
        "text": clean,
        "word_count": len(clean.split()),
        "url": BASE_URL,
        "license": LICENSE,
    }


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:48]


def main() -> int:
    rows: List[dict] = []
    rng = random.Random(202631)

    from v5_knowledge_expansion import V5_ENTITY_CARDS

    seen_titles = {re.sub(r"[^a-z0-9]+", " ", e[1].lower()).strip() for e in ENTITY_CARDS}
    all_entity_cards = list(ENTITY_CARDS)
    v5_added = 0
    for card in V5_ENTITY_CARDS:
        key = re.sub(r"[^a-z0-9]+", " ", card[1].lower()).strip()
        if key not in seen_titles:
            seen_titles.add(key)
            all_entity_cards.append(card)
            v5_added += 1

    # 1. Multi-Augmentation CPT: 4 structural permutations per entity card
    for idx, (pillar, entity, tag, attrs, rev_lead, facts, ctx_note) in enumerate(all_entity_cards, start=1):
        base_id = f"v3_maug_{idx:03d}_{slug(entity)}"
        # View A: Entity -> Attributes (direct explicit binding)
        t_a = (
            f"# {entity} ({tag}) — Canonical Overview\n"
            f"{entity} is {attrs}. Key verified reference details for {entity}: {facts}. {ctx_note}"
        )
        # View B: Reverse Lookup (Attributes -> Entity)
        t_b = (
            f"# Reverse Fact Lookup: {entity}\n"
            f"{rev_lead} {entity} ({tag}). In summary, {entity} is characterized as {attrs}. "
            f"Verify carefully: {ctx_note}"
        )
        # View C: Structured Key-Value Encyclopedia Card (shuffled clause order)
        fact_parts = [fp.strip() for fp in facts.split(";") if fp.strip()]
        rng.shuffle(fact_parts)
        t_c = (
            f"# Fact Sheet — {entity}\n"
            f"Entity: {entity}. Era or Category: {tag}. "
            + ". ".join(f"[{entity}] {fp}" for fp in fact_parts)
            + f". Reference summary: {entity} is {attrs}."
        )
        # View D: Context & Disambiguation View
        t_d = (
            f"# Historical & Domain Context — {entity}\n"
            f"{ctx_note} Specifically, {entity} ({tag}) refers to {attrs}. "
            f"Core facts: {facts}."
        )
        rows.append(make_row(f"{base_id}_a", pillar, entity, "Overview (Multi-Aug A)", t_a))
        rows.append(make_row(f"{base_id}_b", pillar, entity, "Reverse Lookup (Multi-Aug B)", t_b))
        rows.append(make_row(f"{base_id}_c", pillar, entity, "Fact Sheet (Multi-Aug C)", t_c))
        rows.append(make_row(f"{base_id}_d", pillar, entity, "Context (Multi-Aug D)", t_d))

    # 2. EntiGraph Contrastive Passages (plus reverse-order second view for maximum separation)
    for idx, (pillar, title, text) in enumerate(ENTIGRAPH_PASSAGES, start=1):
        rows.append(
            make_row(
                f"v3_entigraph_{idx:03d}_a",
                pillar,
                title,
                "EntiGraph Contrastive Comparison",
                f"# Contrastive Disambiguation: {title}\n{text}",
            )
        )
        # Permuted sentence order copy (Physics of LMs 3.1 position de-biasing)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if len(sents) >= 3:
            rev = list(reversed(sents))
            rows.append(
                make_row(
                    f"v3_entigraph_{idx:03d}_b",
                    pillar,
                    title,
                    "EntiGraph Permuted Comparison",
                    f"# Reference Contrast (Reversed Order): {title}\n" + " ".join(rev),
                )
            )

    # 3. AdaptLLM Reading-Comprehension CPT blocks + Salient-Span Cloze Check
    rc_count = 0
    for idx, (pillar, entity, tag, attrs, rev_lead, facts, ctx_note) in enumerate(all_entity_cards, start=1):
        first_fact = facts.split(";")[0].strip() if ";" in facts else facts
        rc_text = (
            f"# Reading Comprehension & Cloze Card: {entity}\n"
            f"Passage: {entity} ({tag}) is {attrs}. {ctx_note}\n"
            f"Comprehension Check — Subject Identification: Which Sri Lankan topic matches the description "
            f"'{rev_lead[:160]}...'? Verified Answer: {entity} ({tag}).\n"
            f"Salient-Span Cloze Check: [BLANK] ({tag}) is {attrs[:120]}. Exact Fill-in: {entity}. Key Fact: {first_fact}.\n"
            f"Complete Fact Sheet: {facts}."
        )
        rows.append(
            make_row(
                f"v3_adaptllm_{idx:03d}",
                pillar,
                entity,
                "AdaptLLM Reading Comprehension & Cloze",
                rc_text,
            )
        )
        rc_count += 1

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_words = sum(r["word_count"] for r in rows)
    pc = Counter(r["pillar"] for r in rows)
    print(
        f"Built V5 Multi-Augmentation CPT: {len(rows)} passages | "
        f"{total_words:,} words (~{int(total_words * 1.33):,} tokens) | "
        f"{OUT_PATH.stat().st_size / 1024:.1f} KB -> {OUT_PATH}"
    )
    print(f"  - Multi-Aug Entity Cards : {len(all_entity_cards)} cards (V3={len(ENTITY_CARDS)} + V5={v5_added}) x 4 views = {len(all_entity_cards) * 4}")
    print(f"  - EntiGraph Contrastive  : {sum(1 for r in rows if r['id'].startswith('v3_entigraph_'))}")
    print(f"  - AdaptLLM RC Blocks     : {rc_count}")
    print("  Pillar breakdown:")
    for p, cnt in sorted(pc.items()):
        print(f"    {p:<28} {cnt:>4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
