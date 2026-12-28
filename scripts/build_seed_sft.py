#!/usr/bin/env python3
"""
Build the curated seed SFT dataset and held-out evaluation benchmark for SRI-LANKA-GPT.

Outputs:
  - data/sft/sri_lanka_seed_sft.jsonl  (110 verified Q&A and multi-turn ChatML conversations, 11 per pillar)
  - data/eval/sri_lanka_eval.jsonl     (50 held-out evaluation items, 5 per pillar, zero prompt overlap)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

SYSTEM_PROMPT = (
    "You are SRI-LANKA-GPT, a knowledgeable, accurate, and friendly expert on "
    "Sri Lanka — covering its history, geography, cuisine, culture, festivals, "
    "religions, UNESCO landmarks, wildlife, languages, society, economy, and "
    "governance. Answer clearly and directly from your knowledge without tool "
    "calling. When asked non-Sri-Lanka questions, answer helpfully and normally."
)


def make_conv(user_turns: List[Tuple[str, str]]) -> List[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_text, asst_text in user_turns:
        msgs.append({"role": "user", "content": user_text})
        msgs.append({"role": "assistant", "content": asst_text})
    return msgs


# 110 curated SFT conversations (11 per pillar across all 10 pillars)
SEED_SFT: Dict[str, List[List[Tuple[str, str]]]] = {
    "ancient_medieval_history": [
        [
            (
                "Give me an overview of ancient Sri Lankan kingdoms.",
                "Sri Lanka's recorded civilization began around the 6th century BCE with the arrival of Prince Vijaya and the founding of the Kingdom of Tambapanni. The island's classical era flourished in the Anuradhapura Kingdom (377 BCE–1017 CE), famed for monumental stupas, Buddhism, and vast irrigation reservoirs. After Chola invasions, power shifted to the Polonnaruwa Kingdom (1055–1232 CE), peaking under King Parakramabahu I. Later medieval capitals moved southward through Dambadeniya, Yapahuwa, Kurunegala, Gampola, Kotte, Sitawaka, and finally the Kingdom of Kandy, while the Jaffna Kingdom ruled the northern peninsula.",
            ),
            (
                "Which ancient kingdom lasted the longest?",
                "The Anuradhapura Kingdom lasted the longest by far, serving as Sri Lanka's political and religious capital for roughly 1,400 years from the 4th century BCE until 1017 CE. Its longevity was supported by an intricate network of reservoirs (wewas) and canals engineered to sustain agriculture in the dry zone.",
            ),
        ],
        [
            (
                "Who was Balangoda Man?",
                "Balangoda Man (Homo sapiens balangodensis) refers to prehistoric anatomically modern humans who inhabited Sri Lanka roughly 38,000 years ago, with skeletal remains first discovered near Balangoda in caves such as Fa-Hien Lena and Batadomba Lena. They were hunter-gatherers who used microlithic stone tools, practiced cave burials, and consumed wild grains, nuts, and game, representing some of the earliest evidence of modern humans in South Asia.",
            ),
        ],
        [
            (
                "What is the story of Prince Vijaya?",
                "According to the Mahavamsa, Prince Vijaya was an exiled prince from northeastern India who arrived on Sri Lanka's northwestern coast around 543 BCE with 700 followers. He named the landing place Tambapanni because the reddish sand stained their hands and founded the first recorded royal dynasty on the island. Historians view the chronicle as a mix of legend and memory of early Indo-Aryan migration that blended with indigenous communities.",
            ),
        ],
        [
            (
                "What is the Mahavamsa and why is it important?",
                "The Mahavamsa ('Great Chronicle') is an epic historical poem written in Pali around the 5th century CE by the Buddhist monk Mahanama at the Mahavihara monastery in Anuradhapura. It records Sri Lankan history from the 6th century BCE to the reign of King Mahasena, and later continuations (the Culavamsa) carry it to 1815. It is an invaluable primary source for South Asian history, Buddhist heritage, royal lineages, and ancient engineering.",
            ),
        ],
        [
            (
                "Who was King Devanampiya Tissa?",
                "King Devanampiya Tissa reigned in Anuradhapura from 250 BCE to 210 BCE and was a contemporary of Emperor Ashoka of India. During his rule, Ashoka's son Arahat Mahinda introduced Buddhism to Sri Lanka at Mihintale, transforming the island's culture and architecture. Devanampiya Tissa established the Mahavihara monastery, built the Thuparamaya stupa, and oversaw the planting of the sacred Jaya Sri Maha Bodhi sapling.",
            ),
        ],
        [
            (
                "Tell me about King Dutugamunu.",
                "King Dutugamunu (reigned 161–137 BCE) is one of Sri Lanka's most celebrated monarchs for reunifying the island after defeating King Elara in a famous duel outside Anuradhapura. Beyond warfare, the Mahavamsa praises him for respecting his fallen rival by ordering a monument built at Elara's tomb, and for commissioning monumental Buddhist structures including the Ruwanwelisaya stupa and the nine-story Lovamahapaya (Brazen Palace).",
            ),
        ],
        [
            (
                "Why is King Parakramabahu I remembered?",
                "King Parakramabahu I (reigned 1153–1186 CE) unified Sri Lanka under the Polonnaruwa Kingdom and ushered in a golden age of architecture, literature, and hydraulic engineering. He famously declared that not a single drop of rainwater should flow to the sea without benefiting humanity. His greatest engineering achievement is the Parakrama Samudra ('Sea of Parakrama'), a massive interconnected reservoir system that still irrigates farmland today.",
            ),
        ],
        [
            (
                "How did ancient Sri Lankan irrigation work?",
                "Ancient Sri Lankan engineers built a cascading network of man-made reservoirs (wewas) linked by canals across the dry zone to capture seasonal monsoon rains. A key invention was the bisokotuwa (valve pit), a brick-lined shaft that regulated water pressure safely through giant earthen dams, allowing reservoirs like Kala Wewa, Minneriya, and Parakrama Samudra to store immense volumes of water for rice cultivation year-round.",
            ),
        ],
        [
            (
                "What was the Jaffna Kingdom?",
                "The Jaffna Kingdom (also called the Kingdom of Aryacakravarti) was a Tamil kingdom centered on the northern Jaffna Peninsula from the 13th century until Portuguese conquest in 1619. With its capital at Nallur, it controlled strategic trade routes across the Palk Strait, promoted Tamil literature and Shaivite Hinduism, and engaged in both commerce and rivalry with southern Sinhalese kingdoms such as Kotte and Kandy.",
            ),
        ],
        [
            (
                "What happened during the Kingdom of Kotte?",
                "The Kingdom of Kotte, founded in the early 15th century near modern Colombo, became Sri Lanka's last kingdom to unify the entire island under King Parakramabahu VI (1412–1467), enjoying a vibrant renaissance in Sinhala poetry and sandesha literature. However, internal succession crises after his reign weakened Kotte, allowing Portuguese traders who arrived in 1505 to gain influence and eventually inherit its territory by the late 16th century.",
            ),
        ],
        [
            (
                "Why was the Kingdom of Kandy able to resist European powers for so long?",
                "Established in the central highlands, the Kingdom of Kandy remained independent for over 300 years while Portuguese and Dutch forces controlled the coasts. Its mountainous terrain, dense forests, narrow passes, and monsoon climate favored guerrilla defense by Kandyan forces. Combined with skilled diplomacy, Kandy defeated repeated invasions until internal rivalries among nobles enabled the British to sign the Kandyan Convention in 1815.",
            ),
        ],
    ],
    "colonial_modern_history": [
        [
            (
                "Which European powers colonized Sri Lanka and when?",
                "Sri Lanka experienced three consecutive European colonial periods spanning more than 440 years. The Portuguese arrived in 1505 and controlled coastal regions until the Dutch East India Company (VOC) displaced them between 1638 and 1658. The British captured Dutch coastal holdings in 1796, annexed the interior Kingdom of Kandy in 1815 to rule the entire island as British Ceylon, and held power until independence on February 4, 1948.",
            ),
            (
                "What lasting legacies did each power leave behind?",
                "The Portuguese introduced Roman Catholicism, surnames like Silva and Fernando, baila music, and foods such as chili and bread. The Dutch established Roman-Dutch law (still a foundation of Sri Lankan civil law), canals, and forts like Galle Fort. The British left the English language, parliamentary democracy, a nationwide railway and road network, and the tea, rubber, and coconut plantation economy.",
            ),
        ],
        [
            (
                "What was the Kandyan Convention of 1815?",
                "Signed on March 2, 1815 between British Governor Robert Brownrigg and Kandyan chieftains, the Kandyan Convention formally ceded the Kingdom of Kandy to the British Crown and ended over 2,300 years of Sri Lankan monarchy. The treaty deposed King Sri Vikrama Rajasinha while promising to preserve traditional Kandyan laws, customs, and the protection of Buddhism. Unrest over broken promises sparked the Uva-Wellassa Rebellion of 1817–1818.",
            ),
        ],
        [
            (
                "What were the Donoughmore and Soulbury Constitutions?",
                "The Donoughmore Constitution of 1931 introduced universal adult franchise to Ceylon—making it one of the first Asian territories where all men and women could vote—alongside an executive committee system. The Soulbury Constitution of 1947 established a Westminster-style parliamentary system with a bicameral legislature and paved the way for Ceylon's peaceful transition to Dominion status and independence in 1948.",
            ),
        ],
        [
            (
                "Who was D. S. Senanayake?",
                "Don Stephen Senanayake (1884–1952) was the leader of Sri Lanka's peaceful independence movement and became the first Prime Minister of independent Ceylon in 1948. Revered as the 'Father of the Nation,' he helped unify diverse communities through the United National Party and championed major dry-zone agricultural and colonization schemes, including the massive Gal Oya irrigation project to restore food self-sufficiency.",
            ),
        ],
        [
            (
                "Why is Sirimavo Bandaranaike historically significant?",
                "Sirimavo Bandaranaike made world history in July 1960 when she became the world's first elected female head of government as Prime Minister of Ceylon. She served three terms (1960–1965, 1970–1977, and 1994–2000). During her second term, the 1972 constitution was enacted, making the country a republic and officially renaming Ceylon to Sri Lanka.",
            ),
        ],
        [
            (
                "What changed under the 1972 Constitution?",
                "The 1972 Constitution severed Sri Lanka's remaining constitutional links to the British Crown, replacing the Dominion of Ceylon with the Free, Sovereign, and Independent Republic of Sri Lanka. It created the office of a ceremonial President, replaced the bicameral parliament with a unicameral National State Assembly, gave Buddhism the 'foremost place' while protecting other faiths, and strengthened state control over the economy.",
            ),
        ],
        [
            (
                "What did the 1978 Constitution introduce?",
                "Spearheaded by J. R. Jayewardene, the 1978 Constitution transformed Sri Lanka from a Westminster parliamentary system into a semi-presidential republic led by a directly elected Executive President. It renamed the country the Democratic Socialist Republic of Sri Lanka, replaced first-past-the-post voting with proportional representation, designated Tamil as a national language, and coincided with economic liberalization.",
            ),
        ],
        [
            (
                "Summarize the causes and end of the Sri Lankan Civil War.",
                "The Sri Lankan Civil War (1983–2009) grew out of decades of post-independence political, linguistic, and ethnic tensions between the Sinhalese majority and the Sri Lankan Tamil minority, escalating sharply after the July 1983 riots. Fighting occurred primarily between the Sri Lankan government and the Liberation Tigers of Tamil Eelam (LTTE), a separatist group seeking an independent state in the north and east. The conflict ended in May 2009 with the military defeat of the LTTE, leaving deep humanitarian scars and ongoing reconciliation efforts.",
            ),
        ],
        [
            (
                "How did the 2004 Indian Ocean tsunami affect Sri Lanka?",
                "On December 26, 2004, a magnitude 9.1 earthquake off Sumatra triggered massive tsunami waves that struck over two-thirds of Sri Lanka's coastline within two hours. It was one of the deadliest natural disasters in the island's history, killing more than 35,000 people, displacing over half a million, and devastating coastal towns, fishing fleets, and the southern railway—including the tragic Queen of the Sea train disaster at Peraliya.",
            ),
        ],
        [
            (
                "What was the Uva-Wellassa Rebellion of 1817–1818?",
                "The Uva-Wellassa Rebellion (also known as the Third Kandyan War) was the first major armed uprising against British rule in Sri Lanka, erupting just two years after the 1815 Kandyan Convention. Led by chieftains such as Keppetipola Disawe, rebels fought to restore the Kandyan monarchy and traditional governance. The British suppressed the revolt harshly using scorched-earth tactics in Uva and Wellassa, crippling resistance in the highlands for decades.",
            ),
        ],
        [
            (
                "What happened during the 2022 Sri Lankan economic crisis and Aragalaya protests?",
                "In 2022, Sri Lanka faced its worst economic crisis since independence, marked by severe foreign-exchange shortages, power cuts, fuel queues, sovereign debt default, and soaring inflation caused by policy missteps, tax cuts, global shocks, and pandemic-era tourism collapse. Public anger sparked the peaceful, nationwide 'Aragalaya' ('Struggle') protest movement centered at Galle Face Green in Colombo, leading to political resignations, an interim government, and an IMF economic recovery program.",
            ),
        ],
    ],
    "geography_climate": [
        [
            (
                "What is Sri Lanka?",
                "Sri Lanka, officially the Democratic Socialist Republic of Sri Lanka, is a pear-shaped island nation in South Asia celebrated for its ancient Buddhist and Hindu heritage, lush biodiversity, world-famous Ceylon tea, and rich culinary traditions. Historically known as Ceylon, Serendib, and Taprobane, it has a population of over 22 million people and blends South Asian roots with centuries of Indian Ocean maritime history.",
            ),
            (
                "Where is Sri Lanka located?",
                "Sri Lanka lies in the Indian Ocean, just south of the southern tip of India, separated from the Indian mainland by the narrow Palk Strait and the Gulf of Mannar. It sits roughly between 5°N and 10°N latitude, giving it a warm tropical climate and placing it along major historic shipping lanes connecting East Asia, the Middle East, Europe, and Africa.",
            ),
        ],
        [
            (
                "What is the capital of Sri Lanka?",
                "Sri Lanka has two capitals: Sri Jayawardenepura Kotte (commonly called Kotte) is the official administrative and legislative capital where Parliament sits, while Colombo—just a few kilometers west—is the commercial, financial, and judicial capital and the country's largest city.",
            ),
        ],
        [
            (
                "How many provinces and districts does Sri Lanka have?",
                "Sri Lanka is divided into 9 provinces and 25 administrative districts. The 9 provinces are Western, Central, Southern, Northern, Eastern, North Western, North Central, Uva, and Sabaragamuwa. Each province is governed by a Provincial Council, while districts serve as the primary administrative units for central government services.",
            ),
        ],
        [
            (
                "Describe Sri Lanka's monsoon climate.",
                "Sri Lanka has a tropical monsoon climate shaped by two main wind systems and its central mountain range. The southwest monsoon (Yala) brings rain to the south, west, and central highlands from May to September, while the northeast monsoon (Maha) brings rain to the north and east from December to February. Because the highlands act as a barrier, one coast is usually sunny when the other is rainy, making the island a year-round destination.",
            ),
        ],
        [
            (
                "What is the difference between the wet zone and dry zone in Sri Lanka?",
                "The wet zone covers the southwestern quarter and central highlands, receiving over 2,500 mm of rain annually and supporting lush rainforests, tea, rubber, and dense settlements. The dry zone covers the northern, eastern, and southeastern plains, receiving less and more seasonal rainfall (often under 1,750 mm) and relying historically on ancient irrigation tanks (wewas) for paddy farming and dry scrub forest wildlife habitats.",
            ),
        ],
        [
            (
                "What are the major rivers in Sri Lanka?",
                "Sri Lanka has 103 rivers radiating outward from the Central Highlands to the ocean. The longest is the Mahaweli River (about 335 km), which flows northeast to Trincomalee and powers major hydroelectric dams and irrigation projects. Other key rivers include the Malvathu Oya, Kala Oya, Kelani River (flowing through Colombo), Kalu Ganga, and Walawe Ganga.",
            ),
        ],
        [
            (
                "What is the tallest mountain in Sri Lanka?",
                "The tallest peak in Sri Lanka is Pidurutalagala (also known as Mount Pedro), rising to 2,524 meters (8,281 feet) above sea level near Nuwara Eliya in the Central Province. Other famous high peaks include Kirigalpotta, Thotupola Kanda, and the sacred summit of Sri Pada (Adam's Peak) at 2,243 meters.",
            ),
        ],
        [
            (
                "Tell me about the Knuckles Mountain Range.",
                "The Knuckles Mountain Range (Dumbara Kanduvetiya) is a rugged UNESCO-listed highland range northeast of Kandy, named by British surveyors for its peaks resembling the knuckles of a clenched fist. Spanning mist-shrouded cloud forests, grasslands, and terraced villages, it holds extraordinary biodiversity with many endemic amphibians, reptiles, birds, and orchids found nowhere else on Earth.",
            ),
        ],
        [
            (
                "What is Trincomalee famous for geographically?",
                "Trincomalee, on Sri Lanka's northeast coast, possesses one of the world's largest and finest natural deep-water harbors, sheltered by headlands and valued for centuries by maritime powers from ancient traders to the British Royal Navy. Nearby attractions include Koneswaram Temple perched atop Swami Rock, hot springs at Kanniya, and Pigeon Island Marine National Park.",
            ),
        ],
        [
            (
                "Why is Galle significant in southern Sri Lanka?",
                "Galle is the capital of the Southern Province and a historic port city on the southwestern tip of the island. Before Colombo rose during British rule, Galle served as Sri Lanka's main maritime hub for Arab, Persian, Chinese, Portuguese, and Dutch traders. Its fortified old town, Galle Fort, sits on a rocky peninsula overlooking the Indian Ocean and remains one of Asia's best-preserved colonial seaports.",
            ),
        ],
        [
            (
                "What is Adam's Bridge (Rama's Bridge)?",
                "Adam's Bridge, also known as Rama's Bridge or Rama Setu, is a 48-kilometer chain of natural limestone shoals, sandbars, and reefs connecting Mannar Island in northwestern Sri Lanka to Pamban Island off southeastern India. Separating the Palk Strait from the Gulf of Mannar, the shallow crossing is revered in Hindu tradition and holds rich marine biodiversity and geological interest.",
            ),
        ],
    ],
    "cuisine_food": [
        [
            (
                "What is traditional Sri Lankan food?",
                "Sri Lankan cuisine is bold, aromatic, and deeply shaped by fresh coconut, fragrant spices (cinnamon, cardamom, cloves, curry leaves, pandan), chili, and tropical seafood. The staple meal is rice and curry, featuring steamed rice paired with spicy meat or fish curries, creamy dhal (lentils), coconut-milk vegetable dishes, crisp papadam, and tangy sambols like pol sambol. Other iconic dishes include hoppers (appa), string hoppers (idiyappam), kottu roti, kiribath, lamprais, and sweet watalappam.",
            ),
            (
                "What makes Sri Lankan curries different from Indian curries?",
                "Sri Lankan curries rely much more heavily on fresh coconut milk, roasted dark curry powder, pandan leaves (rampe), curry leaves (karapincha), lemongrass, and dried Maldive fish (umbalakada) for deep umami flavor. They also often incorporate souring agents like goraka (garcinia) or tamarind and tend to have a sharper, brighter chili heat than many North Indian creamy curries.",
            ),
        ],
        [
            (
                "What are hoppers (appa) and string hoppers (idiyappam)?",
                "Hoppers (appa) are bowl-shaped fermented rice-flour and coconut-milk pancakes cooked in small rounded pans until the edges turn crisp and lacy while the center stays soft; popular varieties include egg hoppers and sweet milk hoppers. String hoppers (idiyappam) are delicate steamed nests made from rice flour dough pressed through a sieve, usually eaten for breakfast or dinner with coconut sambol, dhal, and spicy fish curry (kiri hodi).",
            ),
        ],
        [
            (
                "What is kottu roti?",
                "Kottu roti is Sri Lanka's most famous street food, born in the eastern coastal town of Batticaloa in the 1960s or 1970s. It is made by rhythmically chopping godamba flatbread on a sizzling hot iron griddle together with eggs, vegetables, spices, savory curry gravy, and optional chicken, beef, seafood, or cheese. The unmistakable metallic clanking of the chopping blades signals kottu stalls across the island every evening.",
            ),
        ],
        [
            (
                "When do Sri Lankans eat kiribath?",
                "Kiribath—rice simmered in rich coconut milk until creamy and cut into diamond-shaped wedges—is Sri Lanka's ceremonial dish of auspicious beginnings. It is traditionally eaten on the first morning of every month, during Sinhala and Tamil New Year (Avurudu), at weddings, and before major exams or journeys. It is commonly paired with spicy lunu miris (chili-onion relish) or sweet jaggery and banana.",
            ),
        ],
        [
            (
                "What is lamprais and where did it come from?",
                "Lamprais (from the Dutch word 'lomprijst', meaning packet of food) is a beloved Burgher heritage dish combining Dutch and Sri Lankan flavors. It features fragrant rice cooked in meat stock, a mixed meat curry, frikkadel (spiced meatballs), ash plantain, brinjal moju (sweet-and-sour eggplant pickle), seeni sambol, and blachan (shrimp paste), all wrapped in a banana leaf and gently baked for an extraordinary aroma.",
            ),
        ],
        [
            (
                "What is pol sambol?",
                "Pol sambol is a vibrant, everyday Sri Lankan coconut relish made by grinding freshly grated coconut with red chili powder or dried chilies, red onions, lime juice, salt, and often dried Maldive fish. Its tangy, spicy, fresh crunch accompanies almost any meal—especially rice and curry, kiribath, hoppers, string hoppers, and roast paan (crusty bread).",
            ),
        ],
        [
            (
                "Explain Ambul Thiyal.",
                "Ambul Thiyal (sour fish curry) is a classic southern Sri Lankan dry curry typically made with firm fish such as tuna. Cubes of fish are coated in a dark paste of black pepper, cinnamon, garlic, ginger, curry leaves, and dried goraka (Brindle berry) pulp, then slow-cooked with minimal water until rich, tangy, and aromatic. Traditionally, the high acidity and pepper helped preserve the fish for days without refrigeration.",
            ),
        ],
        [
            (
                "What is Ceylon cinnamon and why is it special?",
                "Ceylon cinnamon (Cinnamomum verum), native to Sri Lanka and known as 'true cinnamon,' is prized worldwide for its delicate, sweet, floral aroma and thin, papery, layered quills that crumble easily. Unlike the thicker, darker cassia cinnamon grown elsewhere, true Ceylon cinnamon contains very low levels of coumarin, making it safer and more refined for daily culinary use and baking.",
            ),
        ],
        [
            (
                "Why is Ceylon tea world famous?",
                "Grown across distinct microclimates—from brisk, aromatic high-grown teas in Nuwara Eliya and Dimbula to bold, malty low-grown teas in Ruhuna—Ceylon tea is celebrated for its bright flavor, clean finish, and hand-picked two-leaves-and-a-bud quality. Introduced commercially by Scottish planter James Taylor in 1867 after coffee blight struck the island, Sri Lankan tea remains one of the country's most iconic exports and cultural staples.",
            ),
        ],
        [
            (
                "What are popular Sri Lankan desserts and sweets?",
                "Classic Sri Lankan desserts highlight coconut milk and kithul palm treacle (jaggery syrup). Favorites include watalappam (a spiced coconut custard pudding steamed with kithul jaggery and cardamom, associated with the Malay community), kiri pani (buffalo curd drizzled with thick kithul treacle), and traditional Avurudu oil cakes like kavum, kokis (crispy rosette cookies), and athirasa.",
            ),
        ],
        [
            (
                "What is kola kenda?",
                "Kola kenda is a traditional, nutritious Sri Lankan herbal rice porridge served warmly for breakfast. It blends freshly squeezed juice from green leafy herbs—most commonly gotu kola (pennywort), hathawariya, or welpenela—with cooked red rice, thick coconut milk, garlic, ginger, and a pinch of salt, typically accompanied by a bite of dark kithul jaggery.",
            ),
        ],
    ],
    "culture_arts_festivals": [
        [
            (
                "What is Sinhala and Tamil New Year (Avurudu / Puthandu)?",
                "Sinhala and Tamil New Year—celebrated annually on April 13 and 14—marks the traditional end of the harvest season and the sun's astrological transition into Aries. Both Sinhalese and Tamil communities observe auspicious timings (nakath) for lighting the hearth, boiling milk until it overflows for prosperity, eating the first meal of kiribath, exchanging gifts, and playing traditional folk games like pillow-fighting (kotta pora) and Pancha Keliya.",
            ),
            (
                "What is the significance of Nonagathaya during New Year?",
                "Nonagathaya (also known as Punya Kalaya) is the neutral, transitional period between the old year ending and the new year beginning. During these hours, people pause all worldly work and cooking, visit temples or covils for religious reflection, and prepare mentally and spiritually for the fresh auspicious start of the new year.",
            ),
        ],
        [
            (
                "How is Vesak celebrated in Sri Lanka?",
                "Vesak, falling on the full moon Poya day in May, is Sri Lanka's most sacred Buddhist festival, commemorating the birth, enlightenment, and passing (parinirvana) of Gautama Buddha. Streets and homes glow with colorful handmade Vesak lanterns (koodu) and towering illuminated pandals (thorana) depicting Jataka stories. Generous communities set up dansal stalls offering free food, tea, and drinks to passersby, while many Buddhists observe the eight precepts at temples.",
            ),
        ],
        [
            (
                "What is the Kandy Esala Perahera?",
                "The Kandy Esala Perahera is one of Asia's oldest and grandest Buddhist pageants, held annually over ten nights in July or August to honor the Sacred Tooth Relic at Sri Dalada Maligawa and four guardian deities. The dazzling night procession features hundreds of traditional Kandyan dancers, acrobatic whip-crackers, fire spinners, drummers playing the geta bera, and lavishly adorned elephants—culminating with the majestic Maligawa Tusker carrying the golden relic casket.",
            ),
        ],
        [
            (
                "Describe the three main traditional dance styles of Sri Lanka.",
                "Sri Lanka has three classical dance traditions: Kandyan (Udarata) dance from the central highlands, famed for athletic leaps, Ves headdress, and geta bera drums; Low-Country (Pahatharata) dance from the southern coast, strongly associated with healing rituals, vivid wooden masks, and yak bera drums; and Sabaragamuwa dance, combining rhythmic grace with ceremonial storytelling performed in honor of deities like Saman.",
            ),
        ],
        [
            (
                "What are Ambalangoda traditional masks used for?",
                "Carved from lightweight kaduru wood in the coastal town of Ambalangoda, traditional Sri Lankan masks serve three main genres: Kolam masks for satirical folk dance-dramas depicting villagers and mythic characters, Sanni (Daha Ata Sanniya) masks used in traditional healing rituals representing 18 ailments, and Raksha masks (such as Naga Raksha with cobras) symbolizing protection and good fortune.",
            ),
        ],
        [
            (
                "What is baila music?",
                "Baila is an energetic, upbeat Sri Lankan dance music genre rooted in Afro-Portuguese rhythms brought during the 16th century, fused with local percussion, guitars, and Sinhala lyrics. Played in a catchy 6/8 time signature, baila is essential at Sri Lankan weddings, parties, and celebrations, popularized across generations by legends like Wally Bastian, M. S. Fernando, and the Gypsies.",
            ),
        ],
        [
            (
                "Who was Geoffrey Bawa?",
                "Geoffrey Bawa (1919–2003) was Sri Lanka's most influential architect and the pioneer of 'Tropical Modernism.' His designs seamlessly dissolved the boundary between indoors and outdoors using courtyards, pitched terracotta roofs, reflective pools, verandahs, natural ventilation, and local craftsmanship. Iconic works include the Sri Lankan Parliament building in Kotte, Lunuganga estate, Heritance Kandalama hotel, and his Colombo home, Number 11.",
            ),
        ],
        [
            (
                "What is Thai Pongal and how is it celebrated in Sri Lanka?",
                "Thai Pongal is a joyous Tamil harvest festival celebrated in mid-January to thank the Sun God (Surya), nature, and cattle for an abundant harvest. Families decorate entrances with intricate rice-flour kolam patterns and boil fresh milk and newly harvested rice with jaggery, cardamom, and nuts in a clay pot until it overflows—shouting 'Pongalo Pongal!' to welcome abundance and renewal.",
            ),
        ],
        [
            (
                "Who was Martin Wickramasinghe?",
                "Martin Wickramasinghe (1890–1976), born in Koggala, is regarded as the father of modern Sinhala literature. Through deeply human novels such as Gamperaliya ('Changing Village'), Kaliyugaya, Yuganthaya, Madol Doova, and Viragaya, he captured the social transformations of 20th-century rural Sri Lanka with nuance, realism, and literary elegance.",
            ),
        ],
        [
            (
                "Who was Lester James Peries?",
                "Lester James Peries (1919–2018) was a pioneering filmmaker widely considered the father of artistic Sri Lankan cinema. His landmark 1956 film Rekava broke away from studio melodrama by shooting outdoors in rural Sri Lanka with natural performances. Later masterpieces such as Gamperaliya and Nidhanaya earned international acclaim and established a distinct Sri Lankan cinematic voice.",
            ),
        ],
        [
            (
                "What is Sri Lankan batik?",
                "Sri Lankan batik is a traditional wax-resist textile dyeing craft used to create vivid sarongs, wall hangings, dresses, and shirts. Artisans hand-draw intricate motifs—often inspired by lotus flowers, Kandyan art, elephants, peacocks, and tropical foliage—using melted beeswax and paraffin, dye the fabric in layered colors, and boil off the wax to reveal crisp hand-crafted patterns.",
            ),
        ],
    ],
    "religions_philosophy": [
        [
            (
                "What are the main religions practiced in Sri Lanka?",
                "Sri Lanka is a multi-religious island where four major world faiths coexist: Theravada Buddhism (practiced by roughly 70% of the population, mainly Sinhalese), Hinduism (about 12.6%, mainly Tamils), Islam (about 9.7%, mainly Sri Lankan Moors and Malays), and Christianity (about 7.6%, predominantly Roman Catholic along with Protestant denominations). Major religious holidays from all four faiths are recognized as national public holidays.",
            ),
        ],
        [
            (
                "How did Buddhism come to Sri Lanka?",
                "Buddhism was formally introduced to Sri Lanka in the 3rd century BCE (traditional date 236 BCE) by Arahat Mahinda, son of Indian Emperor Ashoka, who met King Devanampiya Tissa at Mihintale on the Poson full moon day. Soon after, Mahinda's sister Sanghamitta brought a sapling of the sacred Bodhi tree from Bodh Gaya and established the Bhikkhuni (nun) monastic order on the island.",
            ),
        ],
        [
            (
                "What is Sri Dalada Maligawa (the Temple of the Tooth)?",
                "Located in the royal palace complex of Kandy beside Kandy Lake, Sri Dalada Maligawa houses the sacred left canine tooth relic of Gautama Buddha, brought to Sri Lanka from Kalinga in the 4th century CE. Historically, possession of the relic symbolized righteous sovereignty over the island. Today it is Sri Lanka's most revered Buddhist shrine and a UNESCO World Heritage Site.",
            ),
        ],
        [
            (
                "What is the Jaya Sri Maha Bodhi?",
                "Standing in Anuradhapura, the Jaya Sri Maha Bodhi is a sacred fig tree grown from a southern branch of the original Bodhi tree in Bodh Gaya under which Siddhartha Gautama attained enlightenment. Planted in 288 BCE during King Devanampiya Tissa's reign, it is the oldest living human-planted tree in the world with a known planting date and remains a deeply revered pilgrimage site.",
            ),
        ],
        [
            (
                "Why is Sri Pada (Adam's Peak) sacred to multiple religions?",
                "Sri Pada (2,243 m) in the central highlands features a rock formation near the summit resembling a giant footprint, making it sacred to four faiths. Buddhists believe it is the footprint of the Buddha (Sri Pada), Hindus associate it with Lord Shiva (Sivan Oli Padam), Muslims and Christians link it to Adam's first step on Earth (Adam's Peak), and some Christians also associate it with St. Thomas. Pilgrims climb thousands of steps overnight from December to May to watch sunrise over its triangular shadow.",
            ),
        ],
        [
            (
                "What makes Kataragama special?",
                "Kataragama (Ruhunu Maha Kataragama Devalaya) in southeastern Sri Lanka is a rare multi-faith pilgrimage town revered by Hindus, Buddhists, Muslims, and indigenous Veddas alike. Devotees honor the guardian deity Kataragama Deviyo (identified with Hindu god Murugan/Skanda). The complex also sits beside the ancient Kiri Vehera stupa and a mosque and shrine linked to Muslim Sufi heritage, reflecting centuries of shared devotion.",
            ),
        ],
        [
            (
                "Tell me about Nallur Kandaswamy Kovil.",
                "Nallur Kandaswamy Kovil in Jaffna is one of Sri Lanka's most significant and iconic Hindu temples, dedicated to Lord Murugan (Skanda). Featuring a towering golden gopuram and immaculate courtyards, the temple hosts an annual 25-day festival in July–August that draws hundreds of thousands of devotees, complete with elaborate chariot processions (Ther) and traditional devotional music.",
            ),
        ],
        [
            (
                "What is the historical significance of Mihintale?",
                "Mihintale, a misty hilltop complex about 13 km east of Anuradhapura, is revered as the cradle of Buddhism in Sri Lanka. It is where Arahat Mahinda preached his first sermon to King Devanampiya Tissa on Poson Poya day. Visitors climb grand stone stairways lined with ancient stupas, meditation caves, monastic hospitals, and the scenic Aradhana Gala rock.",
            ),
        ],
        [
            (
                "What role does Islam have in Sri Lankan history?",
                "Islam arrived in Sri Lanka early—between the 7th and 9th centuries—carried by peaceful Arab maritime traders who settled along ports like Beruwala, Galle, Colombo, and Trincomalee and intermarried locally, forming the Sri Lankan Moor community. Later, Dutch colonial rulers brought Muslim soldiers and artisans from Java and the Indonesian archipelago, creating Sri Lanka's Malay community. Today, vibrant Islamic heritage thrives across mosques, trade, and cuisine like watalappam and biryani.",
            ),
        ],
        [
            (
                "How did Theravada Buddhism survive and get preserved in Sri Lanka?",
                "Sri Lanka became the historic stronghold of Theravada Buddhism, preserving its earliest scriptures—the Pali Canon (Tipitaka)—first orally and then writing them down for the first time in world history at Aluvihara Rock Temple in Matale during the 1st century BCE. Later, Sri Lankan monastic lineages played a decisive role in reviving Theravada traditions across Myanmar, Thailand, Cambodia, and Laos.",
            ),
        ],
        [
            (
                "What is Kelaniya Raja Maha Vihara known for?",
                "Kelaniya Raja Maha Vihara, near Colombo along the Kelani River, is an ancient Buddhist temple traditionally believed to have been visited by the Buddha during his third visit to Sri Lanka. Though damaged during Portuguese rule and later restored, its shrine room is celebrated for breathtaking 20th-century murals by master artist Solias Mendis depicting key episodes from the Buddha's life and Sri Lankan Buddhist history.",
            ),
        ],
    ],
    "unesco_landmarks": [
        [
            (
                "What are Sri Lanka's 8 UNESCO World Heritage Sites?",
                "Sri Lanka boasts eight UNESCO World Heritage Sites—six cultural and two natural. The six cultural sites are the Sacred City of Anuradhapura, Ancient City of Polonnaruwa, Ancient City of Sigiriya, Old Town of Galle and its Fortifications, Sacred City of Kandy, and Rangiri Dambulla Cave Temple. The two natural sites are the Sinharaja Forest Reserve and the Central Highlands of Sri Lanka.",
            ),
        ],
        [
            (
                "Tell me about Sigiriya Rock Fortress.",
                "Sigiriya ('Lion Rock') is a dramatic 200-meter-high ancient rock citadel in the Matale District built by King Kashyapa I (477–495 CE) as his palace and fortress. Visitors walk through symmetrical water gardens, past vibrant 5th-century frescoes of heavenly maidens, alongside the polished Mirror Wall covered in ancient visitor graffiti, and up through giant sculpted lion paws to the ruined summit palace offering sweeping jungle views.",
            ),
            (
                "What happened to Sigiriya after King Kashyapa's reign?",
                "After King Kashyapa died in battle against his brother Moggallana in 495 CE, the capital moved back to Anuradhapura. Sigiriya was handed back to Buddhist monks and operated as a serene forest monastery until roughly the 13th or 14th century, after which it was gradually abandoned until British explorer Jonathan Forbes rediscovered the site in 1831.",
            ),
        ],
        [
            (
                "What makes the Dambulla Cave Temple unique?",
                "The Rangiri Dambulla Cave Temple (Golden Temple of Dambulla) is Sri Lanka's largest and best-preserved cave temple complex, continuously used for worship for over 2,000 years. Set inside five dramatic granite caverns overlooking the plains, it contains more than 150 Buddha statues—including a monumental 14-meter reclining Buddha—and over 2,100 square meters of intricate murals on rock ceilings and walls.",
            ),
        ],
        [
            (
                "What are the tallest stupas of ancient Anuradhapura?",
                "Anuradhapura's skyline is anchored by colossal brick stupas (dagobas) that ranked among the tallest structures in the ancient world. Jetavanaramaya, built by King Mahasena in the 3rd century CE, originally stood about 122 meters tall—trailing only two Egyptian pyramids at the time. Abhayagiri Vihara and Ruwanwelisaya (built by King Dutugamunu) are similarly monumental feats of ancient brick engineering.",
            ),
        ],
        [
            (
                "What can you see in the Ancient City of Polonnaruwa?",
                "Polonnaruwa offers compact, exceptionally well-preserved ruins from Sri Lanka's 11th–13th century medieval golden age. Highlights include the Gal Vihara (four sublime Buddha sculptures carved into a single granite cliff), the circular Vatadage relic house, the towering brick walls of Lankatilaka, the Royal Palace of Parakramabahu I, and the shimmering Parakrama Samudra reservoir nearby.",
            ),
        ],
        [
            (
                "Why is Sinharaja Forest Reserve globally important?",
                "Sinharaja is Sri Lanka's last major surviving stretch of primary tropical lowland rainforest and a UNESCO Biosphere Reserve and World Heritage Site. It is a global biodiversity hotspot: over 60% of its trees are endemic, and it shelters the vast majority of Sri Lanka's endemic bird species, rare amphibians, purple-faced langurs, and colorful mixed-species bird feeding flocks.",
            ),
        ],
        [
            (
                "What areas are included in the Central Highlands UNESCO site?",
                "Inscribed in 2010, the Central Highlands of Sri Lanka natural World Heritage Site comprises three protected montane wilderness areas: Peak Wilderness Protected Area (home to Sri Pada), Horton Plains National Park (famed for World's End cliff and Baker's Falls), and the Knuckles Conservation Forest. Together they preserve crucial cloud forests and endangered endemics like the Horton Plains slender loris and Sri Lankan leopard.",
            ),
        ],
        [
            (
                "Describe the Nine Arch Bridge in Ella.",
                "The Nine Arch Bridge (often called the Bridge in the Sky) in Demodara near Ella is an iconic railway viaduct built during the British era in 1921. Rising about 24 meters high across a lush valley framed by tea plantations and jungle, it is remarkable because it was constructed entirely of brick, stone, and cement without steel—legend holds steel was diverted to World War I.",
            ),
        ],
        [
            (
                "What is the Lotus Tower in Colombo?",
                "The Colombo Lotus Tower (Nelum Kuluna) is a 350-meter telecommunications, observation, and leisure tower shaped like a blooming lotus bud, opening in 2019 as the tallest self-supported structure in South Asia. Standing beside Beira Lake, it features glowing night-time LED lighting, an observation deck with 360-degree views of Colombo and the Indian Ocean, and a revolving restaurant.",
            ),
        ],
        [
            (
                "What is special about Yapahuwa Rock Fortress?",
                "Yapahuwa served briefly as Sri Lanka's royal capital in the late 13th century under King Buwanekabahu I, who fortified the steep 90-meter granite rock to shelter the Sacred Tooth Relic from invasions. Today it is celebrated for its extraordinarily ornate ornamental stone staircase—one of the finest surviving examples of medieval Sinhalese sculpture—adorned with lions, dancers, musicians, and floral motifs.",
            ),
        ],
        [
            (
                "Describe the Galle Dutch Fort.",
                "Built initially by the Portuguese in 1588 and extensively fortified by the Dutch from 1649 onward, Galle Fort is a living 17th-century walled town spanning about 36 hectares. Inside its massive coral-and-granite ramparts lie cobbled streets, red-tiled Dutch villas, the historic Dutch Reformed Church, the iconic white Galle Lighthouse, boutique cafes, and active residences seamlessly fusing European and South Asian styles.",
            ),
        ],
    ],
    "wildlife_biodiversity": [
        [
            (
                "Why is Sri Lanka considered a top wildlife destination?",
                "Despite its small size (about 65,610 sq km), Sri Lanka is one of the world's richest biodiversity hotspots—sometimes called 'the Big Five' safari island of Asia. Visitors can spot Asian elephants, Sri Lankan leopards, sloth bears, blue whales, and sperm whales all within a single short trip, alongside hundreds of bird, reptile, and amphibian species across rainforests, plains, coral reefs, and cloud forests.",
            ),
        ],
        [
            (
                "Tell me about the Sri Lankan elephant.",
                "The Sri Lankan elephant (Elephas maximus maximus) is the largest of the three recognized Asian elephant subspecies, distinguished by darker skin and characteristic pink depigmentation patches on its ears, face, and trunk. Notably, only a small percentage of Sri Lankan males grow tusks (called tuskers). Wild elephants thrive in parks such as Udawalawe, Minneriya, Kaudulla, Yala, and Wilpattu.",
            ),
        ],
        [
            (
                "What is 'The Gathering' at Minneriya?",
                "The Gathering is the largest annual seasonal congregation of wild Asian elephants in the world, taking place around the ancient Minneriya (and nearby Kaudulla) reservoirs in the dry season between July and October. As surrounding watering holes dry up, lush fresh grass exposed along the receding tank bed draws anywhere from 200 to over 300 elephants together to feed, bathe, and socialize.",
            ),
        ],
        [
            (
                "What makes Yala National Park famous?",
                "Yala National Park, on Sri Lanka's southeastern coast, is the country's most visited wildlife sanctuary and boasts one of the highest densities of leopards in the world (specifically Block 1). Spanning scrub jungle, coastal lagoons, dunes, and rocky outcrops, Yala is also home to herds of elephants, sloth bears, mugger crocodiles, spotted deer, peacocks, and vibrant coastal waterbirds.",
            ),
        ],
        [
            (
                "How is Wilpattu National Park different from Yala?",
                "Wilpattu, located in the northwest, is Sri Lanka's largest and oldest national park. It is uniquely named after its natural sand-rimmed rainwater lakes called 'villus' (over 60 of them), which dot dense, tranquil forest cover. Compared to busy Yala, Wilpattu feels wilder and quieter and is prized for spotting elusive Sri Lankan leopards, sloth bears, barking deer, and abundant wetland birdlife.",
            ),
        ],
        [
            (
                "Describe the Sri Lankan leopard.",
                "The Sri Lankan leopard (Panthera pardus kotiya) is an endemic subspecies found nowhere else on Earth. Because it is the island's apex terrestrial predator with no lions or tigers competing for food, it has evolved slightly larger builds and less arboreal habits, often resting confidently on open dirt tracks, rocks, and riverbanks in Yala, Wilpattu, and Horton Plains.",
            ),
        ],
        [
            (
                "Where can you see blue whales in Sri Lanka?",
                "Sri Lanka is one of the best places on the planet to observe blue whales year-round, thanks to a steep continental shelf close to shore that brings nutrient-rich deep waters near the coast. Mirissa (on the south coast) is the premier hub from November to April, while Trincomalee (on the northeast coast) offers prime whale watching from roughly May to September, often alongside spinner dolphins and sperm whales.",
            ),
        ],
        [
            (
                "What is the Sri Lankan junglefowl?",
                "The Sri Lankan junglefowl (Gallus lafayettii) is the vibrant endemic national bird of Sri Lanka and a close wild relative of the domestic chicken. The male sports fiery orange-red chest plumage, a bright yellow-and-red comb, glossy dark tail feathers, and a loud morning call heard across Sinharaja, Horton Plains, Yala, and wooded hills nationwide.",
            ),
        ],
        [
            (
                "Tell me about Horton Plains National Park and World's End.",
                "Horton Plains is a breathtaking highland plateau over 2,000 meters above sea level filled with sweeping montane grasslands, misty cloud forests, and sparkling streams. Its most dramatic feature is World's End—a sheer cliff plunging nearly 880 meters (2,900 feet) straight down to tea estates and plains below—alongside Baker's Falls waterfall and sightings of sambar deer, bear monkeys, and whistling thrushes.",
            ),
        ],
        [
            (
                "Which primates are endemic to Sri Lanka?",
                "Sri Lanka is home to three notable endemic primates: the mischievous toque macaque (with its distinctive swirling hair crown), the shy purple-faced langur (often seen leaping across rainforest canopies and coastal suburbs), and two species of nocturnal, big-eyed slender loris (red and gray). Conservationists prioritize their forest corridors because habitat fragmentation threatens their survival.",
            ),
        ],
        [
            (
                "What is Bundala National Park famous for?",
                "Bundala National Park, bordering the southern coastline east of Hambantota, is Sri Lanka's first Ramsar Wetland of International Importance. Its shimmering brackish lagoons, salt pans, and dunes host nearly 200 species of birds—including vast migratory flocks of greater flamingos, painted storks, pelicans, and shorebirds escaping northern winters between October and March.",
            ),
        ],
    ],
    "people_languages_society": [
        [
            (
                "What languages are spoken in Sri Lanka?",
                "Sri Lanka recognizes two official languages: Sinhala (an Indo-Aryan language with its own graceful rounded script, spoken by the Sinhalese majority) and Tamil (a classical Dravidian language spoken by Sri Lankan Tamils, Indian Tamils, and many Moors). English is designated by the constitution as the 'link language,' widely used in business, higher education, law, tourism, and inter-community communication.",
            ),
        ],
        [
            (
                "What are the main ethnic communities of Sri Lanka?",
                "Sri Lanka's diverse society includes the Sinhalese (~75%), Sri Lankan Tamils (~11%), Sri Lankan Moors (~9%), Indian (Up-Country) Tamils (~4%), and smaller historic communities including the Burghers (of mixed European and Sri Lankan heritage), Sri Lankan Malays, and the indigenous Vedda people (Wanniyala-Aetto).",
            ),
        ],
        [
            (
                "Who are the Vedda people?",
                "The Vedda (or Wanniyala-Aetto, meaning 'forest dwellers') are the indigenous people of Sri Lanka, tracing their ancestry back tens of thousands of years to prehistoric hunter-gatherers like Balangoda Man. Historically living in harmony with the island's dry-zone forests, hunting, and gathering honey, many Veddas today reside near Dambana and Mahiyanganaya, striving to preserve their ancestral language, songs, and traditions.",
            ),
        ],
        [
            (
                "How did Sri Lanka achieve one of South Asia's highest literacy rates?",
                "Sri Lanka's literacy rate exceeds 92%, largely thanks to the visionary Free Education Act championed by Dr. C. W. W. Kannangara in 1945. It guaranteed tuition-free schooling from kindergarten through state university regardless of income, gender, or background, paired with widespread rural central colleges and strong cultural respect for learning—dramatically improving social mobility and public health.",
            ),
        ],
        [
            (
                "Tell me about Sri Lanka's 1996 Cricket World Cup triumph.",
                "In 1996, Sri Lanka stunned the cricketing world by winning its first ICC Cricket World Cup, defeating Australia by 7 wickets in the final in Lahore. Under captain Arjuna Ranatunga, openers Sanath Jayasuriya and Romesh Kaluwitharana revolutionized One-Day International batting with fearless power-hitting in the first 15 overs, while Aravinda de Silva delivered a legendary unbeaten century and took three wickets in the final.",
            ),
        ],
        [
            (
                "Who is Muttiah Muralitharan?",
                "Muttiah Muralitharan is a legendary Sri Lankan off-spin bowler and the highest wicket-taker in the history of international cricket, claiming a staggering 800 Test wickets and 534 One-Day International wickets. With his extraordinary wrist flexibility and mastery of the 'doosra,' he inspired generations of bowlers and helped lead Sri Lanka to countless historic victories across a career spanning 1992 to 2011.",
            ),
        ],
        [
            (
                "Who is Kumar Sangakkara?",
                "Kumar Sangakkara is widely regarded as one of the greatest batters and wicketkeeper-batters in cricket history. Representing Sri Lanka from 2000 to 2015, he scored over 12,400 Test runs and 14,200 ODI runs, won the 2014 ICC World Twenty20, earned widespread admiration for his eloquent Spirit of Cricket Cowdrey Lecture at Lord's, and later served as President of the Marylebone Cricket Club (MCC).",
            ),
        ],
        [
            (
                "What connection did Arthur C. Clarke have with Sri Lanka?",
                "Renowned British science-fiction author and futurist Sir Arthur C. Clarke (creator of '2001: A Space Odyssey') moved to Sri Lanka in 1956 after falling in love with its oceans and warm hospitality. Living in Colombo for over five decades until his death in 2008, he wrote many iconic novels there—including 'The Fountains of Paradise,' inspired by Sigiriya—and promoted diving, marine conservation, and space technology in the country.",
            ),
        ],
        [
            (
                "How does Sri Lanka's public healthcare system work?",
                "Sri Lanka operates a universal, tax-funded public healthcare system providing free inpatient and outpatient care at government hospitals and clinics islandwide, alongside a private sector and traditional Ayurveda medicine. Thanks to free healthcare, maternal education, and vaccination drives, Sri Lanka has consistently achieved life expectancy and infant mortality metrics far ahead of countries with similar income levels.",
            ),
        ],
        [
            (
                "Who are the Burgher people of Sri Lanka?",
                "The Burghers are a small, culturally distinctive Sri Lankan Eurasian community descended primarily from Dutch, Portuguese, and British settlers who intermarried with Sri Lankans from the 16th century onward. Historically prominent in law, medicine, railways, journalism, and music, Burghers enriched Sri Lankan culture with iconic traditions like lamprais, Love Cake, baila music, and sports.",
            ),
        ],
        [
            (
                "What is unique about Sri Lankan English?",
                "Sri Lankan English (SLE) is a vibrant, recognized variety of English shaped over two centuries alongside Sinhala and Tamil. It features its own crisp cadence, distinct expressions (such as 'short eats' for savory snacks, 'bugger' informally, or 'put a chat'), direct loanwords like 'kottu,' 'machan,' and 'poya,' and a rich body of Sri Lankan English literature by writers like Shyam Selvadurai and Shehan Karunatilaka.",
            ),
        ],
    ],
    "economy_governance_symbols": [
        [
            (
                "What is the symbolism of the Sri Lankan national flag?",
                "Sri Lanka's flag, known as the Lion Flag, uses colors and icons representing unity and heritage. The golden lion holding a sword on a maroon background represents the Sinhalese majority and bravery; the four golden Bo leaves in the corners signify Buddhism's four sublime virtues (Metta, Karuna, Muditha, Upekkha); the teal/green vertical stripe represents the Muslim community; and the saffron/orange stripe represents the Tamil community.",
            ),
        ],
        [
            (
                "What is the national anthem of Sri Lanka?",
                "Sri Lanka's national anthem is 'Sri Lanka Matha' ('Mother Sri Lanka'), composed in 1940 by renowned composer and poet Ananda Samarakoon. Adopted as the official anthem in 1951, it celebrates the island's natural beauty, abundance, cultural diversity, and unity. It is officially recognized in both Sinhala and Tamil translations ('Sri Lanka Thaaye').",
            ),
        ],
        [
            (
                "How is Sri Lanka's government structured?",
                "Sri Lanka is a unitary, semi-presidential democratic republic. The Executive branch is headed by a directly elected President (serving a 5-year term) who appoints the Prime Minister and Cabinet from Parliament. Legislative power rests with the unicameral 225-seat Parliament located in Sri Jayawardenepura Kotte, while an independent Judiciary led by the Supreme Court safeguards constitutional and civil law.",
            ),
        ],
        [
            (
                "What currency does Sri Lanka use?",
                "Sri Lanka's official currency is the Sri Lankan rupee (ISO code: LKR, symbol: Rs or රු), subdivided into 100 cents and issued by the Central Bank of Sri Lanka. Banknotes showcase Sri Lankan birds, butterflies, heritage sites, dances, and development landmarks, reflecting the island's natural and cultural diversity.",
            ),
        ],
        [
            (
                "What are Sri Lanka's main exports and economic pillars?",
                "Sri Lanka's economy is driven by apparel and textiles (its largest merchandise export, supplying major global brands with ethical manufacturing), Ceylon tea, rubber products, coconut goods, spices (especially Ceylon cinnamon and black pepper), precious gemstones like blue sapphires, IT/software services, tourism, and remittances from Sri Lankans working overseas.",
            ),
        ],
        [
            (
                "Why is Sri Lanka known as the 'Island of Gems'?",
                "For over two millennia, Sri Lanka—historically called Ratnadipa ('Island of Gems')—has produced some of the world's finest gemstones, mined primarily in Ratnapura ('City of Gems'). It is most celebrated for vivid cornflower-blue Ceylon sapphires (such as the stone in Princess Diana and Kate Middleton's engagement ring), star sapphires, Padparadscha sapphires, rubies, cat's-eye chrysoberyl, and moonstones.",
            ),
        ],
        [
            (
                "Why is the Port of Colombo strategically important?",
                "Sitting directly along the main east-west Indian Ocean shipping lane connecting Europe and the Middle East with East Asia, the Port of Colombo is South Asia's busiest deep-water transshipment hub. Mega container vessels offload cargo destined for Indian and regional ports, making maritime logistics a cornerstone of Sri Lanka's trade and future economic growth.",
            ),
        ],
        [
            (
                "What is the National Emblem of Sri Lanka?",
                "Adopted when Sri Lanka became a republic in 1972, the National Emblem features the golden passing lion holding a sword surrounded by golden lotus petals (purity), encircled by sheaves of paddy (prosperity). At the base stands a traditional ceremonial rice pot (punkalasa) flanked by the sun and moon (eternal harmony), topped by the Buddhist wheel of law (Dharmachakra).",
            ),
        ],
        [
            (
                "How does Sri Lanka's garment industry stand out globally?",
                "Sri Lanka's apparel and textile sector is the country's largest industrial export earner, renowned globally under the banner 'Garments Without Guilt.' Leading Sri Lankan manufacturers focus on high-value activewear, lingerie, and sustainable fashion while emphasizing ethical labor standards, fair wages, eco-friendly LEED-certified factories, and strong environmental stewardship.",
            ),
        ],
        [
            (
                "Explain the role of the Central Bank of Sri Lanka.",
                "Established in 1950 under the Monetary Law Act (and modernized under the Central Bank of Sri Lanka Act of 2023), the Central Bank of Sri Lanka (CBSL) is the nation's independent monetary authority. Its primary mandate is maintaining domestic price stability, safeguarding financial system stability, managing foreign-exchange reserves, issuing the Sri Lankan rupee, and advising the government on economic policy.",
            ),
        ],
        [
            (
                "What are Sri Lanka's national symbols (flower, tree, bird, butterfly, sport)?",
                "Sri Lanka's official national symbols reflect its rich ecology and culture: the national flower is the blue water lily (Nil Manel), the national tree is the ironwood tree (Na), the national bird is the endemic Sri Lankan junglefowl, the national butterfly is the Sri Lankan birdwing, and the official national sport is volleyball (though cricket is by far the most popular sport across the island).",
            ),
        ],
    ],
}

# 50 held-out evaluation questions (5 per pillar), strictly disjoint from SEED_SFT prompts
EVAL_ITEMS: Dict[str, List[Tuple[str, List[str], str]]] = {
    "ancient_medieval_history": [
        (
            "In what year did King Dutugamunu begin his reign over Anuradhapura?",
            ["161 BCE", "Anuradhapura", "Elara"],
            "King Dutugamunu reigned from 161 BCE to 137 BCE after defeating King Elara to unify Anuradhapura.",
        ),
        (
            "What engineering device regulated water pressure inside ancient Sri Lankan reservoir dams?",
            ["bisokotuwa", "valve pit", "pressure"],
            "The bisokotuwa (valve pit) regulated water flow and pressure safely through earthen dams.",
        ),
        (
            "Which medieval king unified Sri Lanka from the Kingdom of Polonnaruwa and built Parakrama Samudra?",
            ["Parakramabahu I", "Polonnaruwa", "Parakrama Samudra"],
            "King Parakramabahu I (1153–1186 CE) unified the island and built the Parakrama Samudra reservoir.",
        ),
        (
            "Who wrote the Pali chronicle Mahavamsa?",
            ["Mahanama", "Mahavihara", "5th"],
            "The Buddhist monk Mahanama wrote the Mahavamsa around the 5th century CE at the Mahavihara monastery.",
        ),
        (
            "Which kingdom ruled the northern Jaffna Peninsula until Portuguese conquest in 1619?",
            ["Jaffna", "Aryacakravarti", "Nallur", "1619"],
            "The Jaffna Kingdom (Aryacakravarti dynasty), centered at Nallur, ruled the north until 1619.",
        ),
    ],
    "colonial_modern_history": [
        (
            "On what exact date did Sri Lanka (Ceylon) gain independence from Britain?",
            ["February 4, 1948", "1948", "Britain"],
            "Ceylon gained independence from Britain on February 4, 1948.",
        ),
        (
            "Which 1931 constitutional reform first gave universal adult suffrage to Ceylon?",
            ["Donoughmore", "1931", "universal"],
            "The Donoughmore Constitution of 1931 introduced universal adult franchise to Ceylon.",
        ),
        (
            "Who became the world's first elected female prime minister in 1960?",
            ["Sirimavo Bandaranaike", "1960", "Ceylon"],
            "Sirimavo Bandaranaike of Ceylon became the world's first elected female head of government in 1960.",
        ),
        (
            "What major legal system did the Dutch leave behind in Sri Lanka?",
            ["Roman-Dutch", "law", "civil"],
            "The Dutch introduced Roman-Dutch law, which remains a foundation of Sri Lanka's civil law.",
        ),
        (
            "In which year did the Sri Lankan Civil War come to an end?",
            ["2009", "May 2009", "LTTE"],
            "The Sri Lankan Civil War ended in May 2009 with the defeat of the LTTE.",
        ),
    ],
    "geography_climate": [
        (
            "Which body of water separates Sri Lanka from mainland India?",
            ["Palk Strait", "Gulf of Mannar", "Indian Ocean"],
            "The Palk Strait (and Gulf of Mannar) separates Sri Lanka from southern India.",
        ),
        (
            "Name the longest river in Sri Lanka and its approximate length.",
            ["Mahaweli", "335", "river"],
            "The Mahaweli River is the longest river in Sri Lanka at roughly 335 kilometers.",
        ),
        (
            "What is the official legislative capital of Sri Lanka?",
            ["Sri Jayawardenepura Kotte", "Kotte", "Parliament"],
            "Sri Jayawardenepura Kotte is Sri Lanka's official administrative and legislative capital.",
        ),
        (
            "Which mountain is the highest peak in Sri Lanka and how tall is it?",
            ["Pidurutalagala", "2,524", "Mount Pedro"],
            "Pidurutalagala (Mount Pedro) is the tallest peak at 2,524 meters (8,281 feet).",
        ),
        (
            "Which months experience the southwest (Yala) monsoon in Sri Lanka?",
            ["May", "September", "southwest"],
            "The southwest (Yala) monsoon brings rain to southern and western Sri Lanka from May to September.",
        ),
    ],
    "cuisine_food": [
        (
            "Which dish consists of chopped godamba flatbread stir-fried on a hot griddle with vegetables, eggs, and curry?",
            ["kottu", "roti", "godamba"],
            "Kottu roti is made by chopping godamba flatbread on an iron griddle with eggs, vegetables, and curry.",
        ),
        (
            "Name the Dutch-Burgher rice and curry dish baked inside a banana leaf.",
            ["lamprais", "banana leaf", "Burgher"],
            "Lamprais is the Burgher dish of spiced rice, meats, and condiments baked inside a banana leaf.",
        ),
        (
            "Which souring ingredient gives southern Sri Lankan Ambul Thiyal fish curry its tangy flavor?",
            ["goraka", "black pepper", "tuna"],
            "Dried goraka (garcinia) pulp combined with black pepper gives Ambul Thiyal its sour, dark flavor.",
        ),
        (
            "What is the scientific name of true Ceylon cinnamon native to Sri Lanka?",
            ["Cinnamomum verum", "true cinnamon", "coumarin"],
            "True Ceylon cinnamon is Cinnamomum verum, prized for its delicate flavor and low coumarin content.",
        ),
        (
            "Which traditional coconut-milk rice dish is eaten for auspicious occasions in Sri Lanka?",
            ["kiribath", "coconut milk", "lunu miris"],
            "Kiribath is ceremonial coconut-milk rice eaten on auspicious occasions and New Year.",
        ),
    ],
    "culture_arts_festivals": [
        (
            "During which full moon festival do Sri Lankan Buddhists hang colorful lanterns and build thorana pandals?",
            ["Vesak", "May", "Buddha"],
            "Vesak, on the May full moon Poya day, features lanterns (koodu), thorana pandals, and free dansal stalls.",
        ),
        (
            "Which coastal town is renowned for traditional wooden Kolam, Sanni, and Raksha masks?",
            ["Ambalangoda", "kaduru", "masks"],
            "Ambalangoda is famous for carving traditional Kolam, Sanni, and Raksha masks from kaduru wood.",
        ),
        (
            "Which architect pioneered Tropical Modernism in Sri Lanka and designed Parliament?",
            ["Geoffrey Bawa", "Tropical Modernism", "Parliament"],
            "Geoffrey Bawa pioneered Tropical Modernism and designed Sri Lanka's Parliament in Kotte.",
        ),
        (
            "In what month is the Kandy Esala Perahera held?",
            ["July", "August", "Tooth Relic"],
            "The Kandy Esala Perahera takes place annually in July or August to honor the Sacred Tooth Relic.",
        ),
        (
            "Which novelist wrote Gamperaliya and Madol Doova?",
            ["Martin Wickramasinghe", "Sinhala", "Koggala"],
            "Martin Wickramasinghe wrote Gamperaliya, Madol Doova, Kaliyugaya, and Yuganthaya.",
        ),
    ],
    "religions_philosophy": [
        (
            "Which sacred tree in Anuradhapura is considered the oldest living human-planted tree with a known date?",
            ["Jaya Sri Maha Bodhi", "288 BCE", "Anuradhapura"],
            "The Jaya Sri Maha Bodhi, planted in 288 BCE in Anuradhapura, is the oldest known human-planted tree.",
        ),
        (
            "Who brought Buddhism to Sri Lanka from India during the 3rd century BCE?",
            ["Mahinda", "Ashoka", "Mihintale"],
            "Arahat Mahinda, son of Emperor Ashoka, introduced Buddhism to King Devanampiya Tissa at Mihintale.",
        ),
        (
            "Where were the Buddhist Pali Canon scriptures first written down in world history?",
            ["Aluvihara", "Matale", "Tipitaka"],
            "The Pali Canon (Tipitaka) was first committed to writing at Aluvihara Rock Temple in Matale in the 1st century BCE.",
        ),
        (
            "Which mountain peak in Sri Lanka is revered simultaneously by Buddhists, Hindus, Muslims, and Christians?",
            ["Sri Pada", "Adam's Peak", "2,243"],
            "Sri Pada (Adam's Peak) is revered by Buddhists, Hindus, Muslims, and Christians alike.",
        ),
        (
            "Which major Hindu temple dedicated to Lord Murugan is famous for its golden gopuram in Jaffna?",
            ["Nallur Kandaswamy", "Jaffna", "Murugan"],
            "Nallur Kandaswamy Kovil in Jaffna is a major Hindu temple dedicated to Lord Murugan.",
        ),
    ],
    "unesco_landmarks": [
        (
            "Which king constructed the rock fortress of Sigiriya in the 5th century CE?",
            ["Kashyapa", "5th century", "Lion Rock"],
            "King Kashyapa I built Sigiriya Rock Fortress during his reign from 477 to 495 CE.",
        ),
        (
            "How many UNESCO World Heritage Sites does Sri Lanka have in total?",
            ["eight", "8", "six cultural"],
            "Sri Lanka has 8 UNESCO World Heritage Sites: 6 cultural and 2 natural.",
        ),
        (
            "Which ancient brick stupa in Anuradhapura originally stood about 122 meters tall?",
            ["Jetavanaramaya", "Mahasena", "Anuradhapura"],
            "Jetavanaramaya, built by King Mahasena, originally stood around 122 meters tall.",
        ),
        (
            "Name the three protected areas inside the Central Highlands natural World Heritage Site.",
            ["Peak Wilderness", "Horton Plains", "Knuckles"],
            "It includes Peak Wilderness Protected Area, Horton Plains National Park, and Knuckles Conservation Forest.",
        ),
        (
            "Near which hill-country town is the steel-free Nine Arch Bridge located?",
            ["Ella", "Demodara", "1921"],
            "The Nine Arch Bridge is located at Demodara near Ella and was completed in 1921 without steel.",
        ),
    ],
    "wildlife_biodiversity": [
        (
            "Which national park in southeastern Sri Lanka is famous for high leopard density?",
            ["Yala", "leopard", "Block 1"],
            "Yala National Park boasts one of the highest densities of Sri Lankan leopards in the world.",
        ),
        (
            "What seasonal wildlife spectacle happens annually at Minneriya reservoir between July and October?",
            ["Gathering", "elephant", "Minneriya"],
            "The Gathering brings hundreds of wild Asian elephants together around Minneriya reservoir.",
        ),
        (
            "Which Sri Lankan park is named after its natural sand-rimmed rainwater lakes called villus?",
            ["Wilpattu", "villus", "largest"],
            "Wilpattu National Park is Sri Lanka's largest park and is named after its natural villus.",
        ),
        (
            "Which endemic bird serves as the national bird of Sri Lanka?",
            ["junglefowl", "Gallus lafayettii", "endemic"],
            "The endemic Sri Lankan junglefowl (Gallus lafayettii) is the national bird.",
        ),
        (
            "Name the two prime coastal towns for watching blue whales in Sri Lanka.",
            ["Mirissa", "Trincomalee", "blue whale"],
            "Mirissa (south coast, Nov–Apr) and Trincomalee (northeast coast, May–Sep) are the top blue whale hubs.",
        ),
    ],
    "people_languages_society": [
        (
            "Which three languages hold constitutional roles in Sri Lanka?",
            ["Sinhala", "Tamil", "English"],
            "Sinhala and Tamil are official languages, and English is constitutionally designated as the link language.",
        ),
        (
            "Who championed the 1945 Free Education Act in Sri Lanka?",
            ["C. W. W. Kannangara", "Kannangara", "1945"],
            "Dr. C. W. W. Kannangara introduced the Free Education Act in 1945.",
        ),
        (
            "Against which team did Sri Lanka win the 1996 Cricket World Cup final?",
            ["Australia", "Lahore", "1996"],
            "Sri Lanka defeated Australia by 7 wickets in Lahore to win the 1996 Cricket World Cup.",
        ),
        (
            "How many Test wickets did Muttiah Muralitharan take in his career?",
            ["800", "Test", "Muralitharan"],
            "Muttiah Muralitharan took a world-record 800 Test wickets.",
        ),
        (
            "What is the traditional name for the indigenous forest-dwelling people of Sri Lanka?",
            ["Vedda", "Wanniyala-Aetto", "Dambana"],
            "The indigenous people are the Vedda (Wanniyala-Aetto), with communities such as Dambana.",
        ),
    ],
    "economy_governance_symbols": [
        (
            "What do the green and saffron vertical stripes on the Sri Lankan flag represent?",
            ["Muslim", "Tamil", "stripes"],
            "The teal/green stripe represents Muslims and the saffron/orange stripe represents Tamils.",
        ),
        (
            "Who composed Sri Lanka's national anthem, Sri Lanka Matha?",
            ["Ananda Samarakoon", "1940", "1951"],
            "Ananda Samarakoon composed 'Sri Lanka Matha' in 1940; it was officially adopted in 1951.",
        ),
        (
            "Which city is famous as Sri Lanka's 'City of Gems'?",
            ["Ratnapura", "sapphire", "gems"],
            "Ratnapura ('City of Gems') is the heart of Sri Lanka's gemstone and sapphire mining industry.",
        ),
        (
            "What is the official national sport of Sri Lanka?",
            ["volleyball", "sport", "cricket"],
            "Volleyball is Sri Lanka's official national sport, even though cricket is the most popular.",
        ),
        (
            "What is the ISO currency code for the Sri Lankan rupee?",
            ["LKR", "rupee", "Central Bank"],
            "The Sri Lankan rupee uses the ISO code LKR and is issued by the Central Bank of Sri Lanka.",
        ),
    ],
}


def norm(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text)


def main() -> int:
    sft_path = Path("data/sft/sri_lanka_seed_sft.jsonl")
    eval_path = Path("data/eval/sri_lanka_eval.jsonl")
    sft_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.parent.mkdir(parents=True, exist_ok=True)

    sft_records: List[dict] = []
    sft_prompts = set()

    for pillar, convos in SEED_SFT.items():
        for idx, turns in enumerate(convos, start=1):
            first_user = norm(turns[0][0])
            if first_user in sft_prompts:
                raise ValueError(f"Duplicate SFT prompt: {turns[0][0]}")
            sft_prompts.add(first_user)
            sft_records.append(
                {
                    "id": f"sft__{pillar}__{idx:03d}",
                    "pillar": pillar,
                    "messages": make_conv(turns),
                }
            )

    eval_records: List[dict] = []
    eval_prompts = set()

    for pillar, items in EVAL_ITEMS.items():
        for idx, (question, keywords, ref_answer) in enumerate(items, start=1):
            nq = norm(question)
            if nq in eval_prompts:
                raise ValueError(f"Duplicate eval question: {question}")
            if nq in sft_prompts:
                raise ValueError(f"Train/eval prompt leakage: {question}")
            eval_prompts.add(nq)
            eval_records.append(
                {
                    "id": f"eval__{pillar}__{idx:03d}",
                    "pillar": pillar,
                    "question": question,
                    "expected_keywords": keywords,
                    "reference_answer": ref_answer,
                }
            )

    with sft_path.open("w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with eval_path.open("w", encoding="utf-8") as f:
        for rec in eval_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Wrote {len(sft_records)} curated SFT conversations -> {sft_path}")
    print(f"Wrote {len(eval_records)} held-out eval items       -> {eval_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
