#!/usr/bin/env python3
"""
Curated high-density Sri Lanka knowledge bank & hard-negative DPO swap library
for SRI-LANKA-GPT V2 (100% self-contained, zero external API needed).

Exports:
  - SYSTEM_PROMPT
  - CURATED_QA_BANK: List[Tuple[str, str, str]]        (question, answer, pillar)
  - CURATED_DPO_SWAPS: List[Tuple[str, str, str, str]] (prompt, chosen, rejected, pillar)
"""

from __future__ import annotations

from typing import List, Tuple

SYSTEM_PROMPT = (
    "You are SRI-LANKA-GPT, a knowledgeable, accurate, and friendly expert on "
    "Sri Lanka — covering its history, geography, cuisine, culture, festivals, "
    "religions, UNESCO landmarks, wildlife, languages, society, economy, and "
    "governance. Answer clearly and directly from your knowledge without tool "
    "calling. When asked non-Sri-Lanka questions, answer helpfully and normally."
)

# Structured factual tables to programmatically generate clean, zero-noise Q&As
PROVINCES_TABLE = [
    ("Western Province", "Colombo", ["Colombo", "Gampaha", "Kalutara"], "Sri Lanka's most populous and economically vital province, housing both Sri Jayawardenepura Kotte and Colombo"),
    ("Central Province", "Kandy", ["Kandy", "Matale", "Nuwara Eliya"], "the mountainous heartland home to the Sacred City of Kandy, Sigiriya, Dambulla, and Ceylon tea highlands"),
    ("Southern Province", "Galle", ["Galle", "Matara", "Hambantota"], "the southern coastal region renowned for Galle Dutch Fort, Mirissa whale watching, and Yala National Park"),
    ("Northern Province", "Jaffna", ["Jaffna", "Kilinochchi", "Mannar", "Mullaitivu", "Vavuniya"], "the northern Tamil cultural heartland spanning the Jaffna Peninsula, Nallur Kovil, and Mannar Island"),
    ("Eastern Province", "Trincomalee", ["Ampara", "Batticaloa", "Trincomalee"], "the scenic eastern coast famous for Trincomalee's natural harbor, Arugam Bay surfing, and Batticaloa where kottu roti began"),
    ("North Western Province (Wayamba)", "Kurunegala", ["Kurunegala", "Puttalam"], "also known as Wayamba, spanning coconut plantations, Yapahuwa fortress, and part of Wilpattu National Park"),
    ("North Central Province", "Anuradhapura", ["Anuradhapura", "Polonnaruwa"], "the dry-zone cradle of Sri Lanka's ancient hydraulic civilization, containing the UNESCO capitals of Anuradhapura and Polonnaruwa"),
    ("Uva Province", "Badulla", ["Badulla", "Moneragala"], "the southeastern highland and dry-zone province featuring Ella, the Nine Arch Bridge, Bambarakanda Falls, and Kataragama"),
    ("Sabaragamuwa Province", "Ratnapura", ["Ratnapura", "Kegalle"], "the gemstone-rich inland province famed for Ratnapura's sapphires, Pinnawala, and part of Sinharaja rainforest"),
]

UNESCO_SITES_TABLE = [
    ("Sacred City of Anuradhapura", "cultural", 1982, "North Central Province", "Sri Lanka's first major capital (377 BCE–1017 CE), home to the Jaya Sri Maha Bodhi tree and giant brick stupas such as Ruwanwelisaya, Abhayagiriya, and Jetavanaramaya"),
    ("Ancient City of Polonnaruwa", "cultural", 1982, "North Central Province", "the medieval capital (1055–1232 CE) celebrated for King Parakramabahu I's Parakrama Samudra reservoir, the Quadrangle, and the granite Buddha sculptures of Gal Vihara"),
    ("Ancient City of Sigiriya", "cultural", 1982, "Matale District, Central Province", "King Kashyapa I's 5th-century CE hilltop citadel ('Lion Rock'), prized for its symmetrical water gardens, frescoes, Mirror Wall graffiti, and colossal lion-paw entrance"),
    ("Sacred City of Kandy", "cultural", 1988, "Central Province", "the last royal capital of independent Sri Lanka (1469–1815), centered around Sri Dalada Maligawa (the Temple of the Sacred Tooth Relic) and Kandy Lake"),
    ("Old Town of Galle and its Fortifications", "cultural", 1988, "Southern Province", "the best-preserved European-built fortified city in South Asia, originally fortified by the Portuguese and extensively rebuilt by the Dutch in the 17th century"),
    ("Rangiri Dambulla Cave Temple", "cultural", 1991, "Matale District, Central Province", "Sri Lanka's largest and best-preserved cave monastery complex, featuring five main caves adorned with 153 Buddha statues and over 2,100 square meters of murals"),
    ("Sinharaja Forest Reserve", "natural", 1988, "Sabaragamuwa and Southern Provinces", "Sri Lanka's last viable primary lowland tropical rainforest, sheltering extraordinarily high endemism among trees, birds, amphibians, and reptiles"),
    ("Central Highlands of Sri Lanka", "natural", 2010, "Central and Sabaragamuwa Provinces", "a serial natural site combining Peak Wilderness Protected Area, Horton Plains National Park, and the Knuckles Conservation Forest, protecting montane cloud forests and rare endemics"),
]

# Hand-crafted core & myth-busting Q&A bank across all 10 pillars
HANDCRAFTED_QA: List[Tuple[str, str, str]] = [
    # --- Ancient & Medieval History ---
    (
        "What were the major achievements of King Vasabha in ancient Anuradhapura?",
        "King Vasabha (reigned 67–111 CE) founded the Lambakanna dynasty in Anuradhapura, fortified the capital's city walls, and pioneered large-scale dry-zone irrigation by constructing 11 major reservoirs and 12 canals. He is also attested in the Vallipuram gold-plate inscription found in Jaffna.",
        "ancient_medieval_history",
    ),
    (
        "Who was King Mahasena and what famous structures did he build?",
        "King Mahasena (reigned 274–301 CE) was one of Anuradhapura's greatest reservoir builders, constructing 16 major tanks including the vast Minneriya Tank, for which grateful farmers later revered him as Minneri Deviyo. He also commissioned the Jetavanaramaya stupa, which originally rose about 122 meters tall.",
        "ancient_medieval_history",
    ),
    (
        "Who was Queen Anula in Sri Lankan history?",
        "Queen Anula (reigned 47–42 BCE) of the Anuradhapura Kingdom is recorded in the Mahavamsa as the first female monarch in Sri Lankan history and one of the earliest sovereign queens in South Asia.",
        "ancient_medieval_history",
    ),
    (
        "What was the significance of the Kingdom of Dambadeniya in medieval Sri Lanka?",
        "Following Kalinga Magha's devastating 1215 invasion of Polonnaruwa, King Vijayabahu III established the Kingdom of Dambadeniya in the 13th century. Under his son King Parakramabahu II, Dambadeniya drove back Magha's forces, safeguarded the Sacred Tooth Relic, and fostered a golden age of Sinhala literature.",
        "ancient_medieval_history",
    ),
    (
        "Why is the rock fortress of Yapahuwa historically important?",
        "Yapahuwa served briefly as the royal capital of Sri Lanka in the late 13th century (c. 1273–1284) under King Bhuvanaikabahu I, who fortified the sheer granite outcrop and built its ornate stone staircase leading to the Tooth Relic shrine before Pandyan invaders captured the relic.",
        "ancient_medieval_history",
    ),
    (
        "How did the ancient ralapanawa and sorowwa work alongside the bisokotuwa?",
        "In ancient Sri Lankan reservoirs (wewas), the ralapanawa was a stone riprap lining along the inner earthen dam face that absorbed wave impact, the bisokotuwa (valve pit) equalized water pressure inside the embankment, and the sorowwa was the sluice outlet releasing irrigation water safely into canals.",
        "ancient_medieval_history",
    ),
    (
        "What was the Yoda Ela (Jaya Ganga) canal?",
        "Built during the 5th century CE under King Dhatusena, the Yoda Ela (Jaya Ganga) was an 87-kilometer engineered canal carrying water from Kala Wewa to Tissa Wewa in Anuradhapura along an astonishingly gentle slope of about 10 to 20 centimeters per kilometer.",
        "ancient_medieval_history",
    ),
    (
        "Who was King Nissanka Malla of Polonnaruwa?",
        "King Nissanka Malla (reigned 1187–1196 CE) succeeded Parakramabahu I in Polonnaruwa and left more stone inscriptions than any other Sri Lankan monarch, including the massive Gal Pota (Stone Book) and the Rankoth Vehera stupa.",
        "ancient_medieval_history",
    ),
    (
        "Who was King Vimaladharmasuriya I of Kandy?",
        "King Vimaladharmasuriya I (reigned 1592–1604) consolidated the independent Kingdom of Kandy, defeated Portuguese expeditions at the Battle of Danture (1594), revived Buddhist ordination, and enshrined the Sacred Tooth Relic in Kandy.",
        "ancient_medieval_history",
    ),
    (
        "Did the Anuradhapura Kingdom end because of British colonization?",
        "No. The Anuradhapura Kingdom ended in 1017 CE following conquest by the South Indian Chola Empire under Rajaraja I and Rajendra I—nearly eight centuries before Britain annexed Kandy in 1815.",
        "ancient_medieval_history",
    ),
    (
        "Was the Mahavamsa originally written in Sinhala?",
        "No. The Mahavamsa was composed in Pali—the classical liturgical language of Theravada Buddhism—around the 5th century CE by the Buddhist monk Mahanama at the Mahavihara monastery in Anuradhapura.",
        "ancient_medieval_history",
    ),
    (
        "Did King Parakramabahu I rule from Anuradhapura?",
        "No. King Parakramabahu I (1153–1186 CE) ruled from the Kingdom of Polonnaruwa, where he unified the island, built the Parakrama Samudra reservoir, and patronized the Gal Vihara sculptures.",
        "ancient_medieval_history",
    ),

    # --- Colonial & Modern History ---
    (
        "What was the Kandyan Convention of 1815?",
        "Signed on 2 March 1815 at the Magul Maduwa in Kandy between British Governor Sir Robert Brownrigg and Kandyan chiefs, the Kandyan Convention deposed King Sri Vikrama Rajasinha, ceded the Kingdom of Kandy to the British Crown, and promised to protect Buddhism and Kandyan customs.",
        "colonial_modern_history",
    ),
    (
        "Why did the 1953 Hartal happen in Ceylon?",
        "The 1953 Hartal was a nationwide civil disobedience strike organized by left-wing parties in August 1953 after Prime Minister Dudley Senanayake's government removed the rice subsidy, causing rice prices to triple. The unrest led Dudley Senanayake to resign in October 1953.",
        "colonial_modern_history",
    ),
    (
        "What was the significance of the 1972 Republican Constitution of Sri Lanka?",
        "Enacted on 22 May 1972 under Prime Minister Sirimavo Bandaranaike's United Front government, the First Republican Constitution ended Ceylon's Dominion status under the British monarch, renamed the country the Republic of Sri Lanka, created a unicameral National State Assembly, and appointed William Gopallawa as the first ceremonial President.",
        "colonial_modern_history",
    ),
    (
        "How did the British replace the Dutch in coastal Ceylon?",
        "During the Napoleonic Wars in 1796, Britain seized the Dutch East India Company's coastal possessions in Ceylon—including Colombo, Galle, and Trincomalee—to prevent them from falling to France. Maritime Ceylon became a British Crown Colony in 1802 under the Treaty of Amiens.",
        "colonial_modern_history",
    ),
    (
        "What role did the coffee blight play in Ceylon's 19th-century economic history?",
        "In the 1870s and 1880s, a fungal leaf disease called Hemileia vastatrix (coffee rust) devastated British Ceylon's booming coffee plantations. Planters rapidly pivoted to tea—pioneered by James Taylor at Loolecondera in 1867—transforming Ceylon into one of the world's leading tea exporters.",
        "colonial_modern_history",
    ),
    (
        "What was the 1983 Black July pogrom and how did it affect Sri Lanka?",
        "Following an LTTE ambush that killed 13 Sri Lankan soldiers in Jaffna on 23 July 1983, anti-Tamil mobs carried out widespread violence, arson, and killings across Colombo and other towns from 24 to 30 July 1983. Known as Black July, it killed hundreds to thousands of Tamils, triggered mass emigration, and marked the full-scale onset of the 26-year civil war.",
        "colonial_modern_history",
    ),
    (
        "What happened to Sri Lanka's international sovereign bonds in December 2024?",
        "Following its April 2022 sovereign debt default and March 2023 IMF Extended Fund Facility, Sri Lanka completed a restructuring exchange of its international sovereign bonds in December 2024 with 98% bondholder participation, a milestone in its economic recovery.",
        "colonial_modern_history",
    ),
    (
        "What happened to Sri Lanka's World Bank income classification in July 2026?",
        "In July 2026, following sustained macroeconomic stabilization and IMF program reviews, the World Bank reclassified Sri Lanka from a lower-middle-income country to an upper-middle-income country.",
        "colonial_modern_history",
    ),
    (
        "Did Sri Lanka gain independence from the Dutch in 1948?",
        "No. Sri Lanka (then Ceylon) gained independence from Britain on 4 February 1948. Dutch rule over coastal Ceylon had ended much earlier in 1796 when British forces took control.",
        "colonial_modern_history",
    ),
    (
        "Was the Sri Lankan Civil War still ongoing in 2015?",
        "No. The Sri Lankan Civil War ended in May 2009 when government forces defeated the LTTE and LTTE leader Velupillai Prabhakaran was killed in Mullaitivu District on 18 May 2009.",
        "colonial_modern_history",
    ),
    (
        "Did Gotabaya Rajapaksa complete his full five-year presidential term?",
        "No. Gotabaya Rajapaksa took office in November 2019 and resigned with effect from 14 July 2022—less than three years into his term—amid the 2022 economic crisis and the Aragalaya protests.",
        "colonial_modern_history",
    ),

    # --- Geography & Climate ---
    (
        "What are Sri Lanka's three main climatic zones?",
        "Sri Lanka is divided into three main agro-climatic zones based on annual rainfall: the Wet Zone in the southwest (receiving over 2,500 mm/year from both monsoons), the Dry Zone across the north, east, and southeast (under 1,750 mm/year, reliant on the northeast monsoon and ancient reservoirs), and the Intermediate Zone lying between them.",
        "geography_climate",
    ),
    (
        "Name the three tallest mountains in Sri Lanka in order.",
        "The three tallest mountains in Sri Lanka are Pidurutalagala (Mount Pedro) at 2,524 meters, Kirigalpotta at 2,388 meters (the tallest peak open to public hiking), and Thotupola Kanda at 2,357 meters. Sri Pada (Adam's Peak) is fifth-tallest at 2,243 meters.",
        "geography_climate",
    ),
    (
        "What is Adam's Bridge (Rama Setu) between Sri Lanka and India?",
        "Adam's Bridge (also known as Rama Setu) is a 48-kilometer chain of natural limestone shoals, sandbanks, and islets stretching between Mannar Island in northwestern Sri Lanka and Pamban Island (Rameswaram) in Tamil Nadu, India, separating the Palk Strait from the Gulf of Mannar.",
        "geography_climate",
    ),
    (
        "Where is Diyaluma Falls and how tall is it?",
        "Diyaluma Falls, located near Koslanda in the Badulla District of Uva Province, is Sri Lanka's second-tallest waterfall at 220 meters (720 feet), famous for the natural infinity pools above its main drop.",
        "geography_climate",
    ),
    (
        "How long is Sri Lanka from north to south and east to west?",
        "Sri Lanka measures approximately 432 kilometers from its northernmost point (Point Pedro) to its southernmost point (Dondra Head), and about 224 kilometers at its widest point from east to west.",
        "geography_climate",
    ),
    (
        "Is Sri Lanka connected to India by a road bridge?",
        "No. Sri Lanka is an island nation separated from southern India by the Palk Strait and Gulf of Mannar. Only a shallow chain of limestone shoals (Adam's Bridge / Rama Setu) lies between Mannar Island and Rameswaram, with no road or rail bridge.",
        "geography_climate",
    ),
    (
        "Is Kandy located on Sri Lanka's coastline?",
        "No. Kandy is an inland hill city located in the Central Province at an elevation of roughly 500 meters above sea level, surrounded by mountains and tea plantations.",
        "geography_climate",
    ),

    # --- Cuisine & Food ---
    (
        "What is the difference between pol sambol, lunu miris, and seeni sambol?",
        "Pol sambol is a fresh, uncooked relish of grated coconut, chili, red onion, lime, and Maldive fish. Lunu miris is a fiery paste of crushed red chilies, shallots, lime, and Maldive fish with no coconut, typically paired with kiribath. Seeni sambol is a slow-cooked sweet and tangy caramelized onion relish flavored with tamarind, cinnamon, and chili.",
        "cuisine_food",
    ),
    (
        "What is Sri Lankan egg hopper (biththara appa)?",
        "An egg hopper (biththara appa) is a crisp, bowl-shaped fermented rice-flour and coconut-milk pancake into which a whole egg is cracked at the center while cooking, then seasoned with salt and black pepper and served hot with lunu miris or curry.",
        "cuisine_food",
    ),
    (
        "What is pol roti in Sri Lankan cuisine?",
        "Pol roti is a rustic, thick Sri Lankan flatbread made from wheat flour, freshly grated coconut, chopped onions, green chilies, and curry leaves, cooked on a flat griddle and commonly eaten for breakfast or dinner with lunu miris or dhal curry.",
        "cuisine_food",
    ),
    (
        "What is Sri Lankan parippu (dhal curry)?",
        "Parippu is Sri Lanka's most ubiquitous everyday curry, made by simmering red split lentils (masoor dhal) with turmeric, curry leaves, pandan leaf (rampe), onion, garlic, mustard seeds, and creamy coconut milk.",
        "cuisine_food",
    ),
    (
        "What is polos curry in Sri Lanka?",
        "Polos curry is a rich, dark slow-simmered curry made from tender young green jackfruit cooked with roasted Sri Lankan curry powder, goraka, curry leaves, cinnamon, and coconut milk until the jackfruit becomes tender and meaty.",
        "cuisine_food",
    ),
    (
        "What is Kithul treacle (kithul pani) and how is it used in Sri Lankan desserts?",
        "Kithul treacle (kithul pani) is a rich, amber palm syrup tapped from the flower sap of the fishtail palm (Caryota urens). It is famously drizzled over buffalo curd (meekiri) as a classic Sri Lankan dessert and boiled down to make kithul jaggery for wattalapam and kavum.",
        "cuisine_food",
    ),
    (
        "What are the main tea-growing regions of Ceylon tea?",
        "Ceylon tea is classified by elevation across seven main regions: Nuwara Eliya, Dimbula, Uva, Uda Pussellawa (high-grown, light and floral), Kandy (mid-grown, balanced), and Sabaragamuwa and Ruhuna (low-grown, bold and malty).",
        "cuisine_food",
    ),
    (
        "Is Ceylon tea native to Sri Lanka like cinnamon?",
        "No. True Ceylon cinnamon (Cinnamomum verum) is native to Sri Lanka, whereas tea (Camellia sinensis) was introduced during the British colonial era and first planted commercially by James Taylor in 1867 at Loolecondera Estate.",
        "cuisine_food",
    ),
    (
        "Are string hoppers made by chopping flatbread on a hot griddle?",
        "No. Chopped flatbread stir-fried on a hot griddle is kottu (or kothu) roti. String hoppers (idiappa) are delicate nests of steamed rice-flour noodles pressed onto small woven mats and eaten with curry and kiri hodi.",
        "cuisine_food",
    ),

    # --- Culture, Arts & Festivals ---
    (
        "What are the main types of traditional Ambalangoda wooden masks?",
        "Artisans in Ambalangoda carve three main traditions of lightweight kaduru-wood masks: Kolam masks for satirical folk dance-dramas, Sanni masks (18 traditional healing ritual masks representing ailments), and Raksha masks (such as Naga Raksha and Gurulu Raksha) used in vibrant processions and folklore.",
        "culture_arts_festivals",
    ),
    (
        "What is Sri Lankan batik and where is it practiced?",
        "Sri Lankan batik is a vibrant wax-resist fabric dyeing craft—introduced via Dutch-Indonesian connections and flourished in the 20th century—producing colorful sarongs, wall hangings, and garments in craft centers such as Mahawewa, Matale, Kandy, and Hikkaduwa.",
        "culture_arts_festivals",
    ),
    (
        "What makes Geoffrey Bawa's Tropical Modernism distinctive?",
        "Geoffrey Bawa's Tropical Modernism blends clean modernist geometry with Sri Lanka's climate and vernacular heritage—using open courtyards, overhanging pitched roofs, reflective water pools, natural cross-ventilation, local timber, and lush gardens, exemplified by Sri Lanka's Parliament at Kotte and Lunuganga estate.",
        "culture_arts_festivals",
    ),
    (
        "What happens during the nonagathe (neutral period) of Sinhala and Tamil New Year?",
        "During Aluth Avurudu in mid-April, nonagathe (Punya Kalaya) is the astrological transitional period between the old year and the new year when households cease everyday work and cooking to focus on temple visits, religious observances, and family games before lighting the hearth at the auspicious minute.",
        "culture_arts_festivals",
    ),
    (
        "Who was Ediriweera Sarachchandra and why is Maname famous?",
        "Professor Ediriweera Sarachchandra was Sri Lanka's premier modern playwright whose 1956 stylized musical drama Maname—followed by Sinhabahu in 1961—revitalized traditional Nadagam folk theater and transformed modern Sinhala stage drama.",
        "culture_arts_festivals",
    ),
    (
        "Is Vesak celebrated in April to mark the solar New Year?",
        "No. Aluth Avurudu (Sinhala and Tamil New Year) is celebrated in mid-April for the solar transit, whereas Vesak is celebrated on the May full moon Poya day to commemorate the birth, enlightenment, and passing (parinibbana) of the Buddha.",
        "culture_arts_festivals",
    ),
    (
        "Is Baila an ancient classical temple drum rhythm from Anuradhapura?",
        "No. Baila is a festive modern coastal music and dance genre that evolved from Portuguese, African Kaffrinha, and local Sri Lankan rhythms rather than ancient Anuradhapura temple rituals.",
        "culture_arts_festivals",
    ),

    # --- Religions & Philosophy ---
    (
        "What are the Pancha Ishwarams of Sri Lanka?",
        "The Pancha Ishwarams are five ancient coastal Hindu temples dedicated to Lord Shiva that historically guarded Sri Lanka's shores: Koneswaram (Trincomalee), Munneswaram (Chilaw), Thiruketheeswaram (Mannar), Naguleswaram (Keerimalai, Jaffna), and Tenavaram (Dondra, Matara).",
        "religions_philosophy",
    ),
    (
        "Why is Mihintale considered the cradle of Buddhism in Sri Lanka?",
        "Mihintale, a sacred mountain peak near Anuradhapura, is where Arahat Mahinda (son of Indian Emperor Ashoka) met King Devanampiya Tissa on Poson full moon day in the 3rd century BCE, formally introducing Theravada Buddhism to Sri Lanka.",
        "religions_philosophy",
    ),
    (
        "Why do followers of four different religions climb Sri Pada (Adam's Peak)?",
        "At the 2,243-meter summit of Sri Pada is a rock depression shaped like a giant footprint: Buddhists revere it as the footprint of the Buddha, Hindus as that of Lord Shiva, and Muslims and Christians associate it with Adam's first step on Earth (or St. Thomas).",
        "religions_philosophy",
    ),
    (
        "What is the significance of Kelaniya Raja Maha Vihara?",
        "Located near Colombo, Kelaniya Raja Maha Vihara is one of Sri Lanka's most sacred Buddhist temples, traditionally revered as a site visited by the Buddha on his third visit to the island and celebrated for its 20th-century murals by Solias Mendis and annual Duruthu Perahera.",
        "religions_philosophy",
    ),
    (
        "What is the Beruwala Ketchchimalai Mosque known for?",
        "Perched on a rocky headland in Beruwala on Sri Lanka's southwest coast, Ketchchimalai Mosque is regarded as one of the oldest Muslim heritage sites in Sri Lanka, linked to early Arab traders who settled along the island's coast from the 8th–10th centuries.",
        "religions_philosophy",
    ),
    (
        "Was Mahayana Buddhism the dominant historical religion of Sri Lanka?",
        "No. Although Mahayana influences briefly appeared (for example at Abhayagiriya), Theravada Buddhism—anchored in the Pali Canon preserved at Anuradhapura's Mahavihara—has been the dominant Buddhist tradition in Sri Lanka since the 3rd century BCE.",
        "religions_philosophy",
    ),

    # --- UNESCO & Landmarks ---
    (
        "What is the Polonnaruwa Vatadage?",
        "The Polonnaruwa Vatadage is a circular stone relic-house inside the Sacred Quadrangle of Polonnaruwa, featuring concentric carved terraces, moonstones (sandakada pahana), guardstones (muragala), and four seated Buddha statues facing the cardinal directions.",
        "unesco_landmarks",
    ),
    (
        "What are the Sigiriya frescoes?",
        "Painted on a sheltered western rock pocket halfway up Sigiriya Rock Fortress in the 5th century CE, the Sigiriya frescoes are vivid ancient murals depicting celestial maidens (apsaras) or royal court women holding flowers, representing the finest surviving examples of classical Sri Lankan painting.",
        "unesco_landmarks",
    ),
    (
        "What is the Jethawanaramaya stupa's historical claim to fame?",
        "Built by King Mahasena in Anuradhapura in the 3rd–4th century CE, Jetavanaramaya originally stood about 122 meters tall, making it the tallest brick structure in the ancient world and third-tallest monument globally after the Great Pyramids of Giza.",
        "unesco_landmarks",
    ),
    (
        "What makes Galle Dutch Fort unique among Sri Lankan UNESCO sites?",
        "Unlike Sri Lanka's ancient monastic ruins, Galle Fort is a living 17th-century European-fortified coastal town enclosed by coral-and-granite ramparts, featuring Dutch-colonial streets, the Galle Lighthouse, the Dutch Reformed Church, museums, and active homes and cafes.",
        "unesco_landmarks",
    ),
    (
        "Is the Colombo Lotus Tower a UNESCO World Heritage Site?",
        "No. The Colombo Lotus Tower (opened in 2019) is a modern telecommunications and observation landmark, not a UNESCO World Heritage Site. Sri Lanka's 8 UNESCO sites are Anuradhapura, Polonnaruwa, Sigiriya, Kandy, Galle Fort, Dambulla Cave Temple, Sinharaja, and the Central Highlands.",
        "unesco_landmarks",
    ),
    (
        "Was Galle Fort built by the British in the 19th century?",
        "No. Galle Fort was initially built by the Portuguese in the late 1500s and extensively fortified in granite and coral by the Dutch in the 17th century; the British later took it over in 1796.",
        "unesco_landmarks",
    ),

    # --- Wildlife & Biodiversity ---
    (
        "What makes the Sri Lankan elephant (Elephas maximus maximus) distinct?",
        "The Sri Lankan elephant is the largest and darkest subspecies of the Asian elephant. Notably, fewer than 10% of wild male Sri Lankan elephants carry visible tusks (tuskers), whereas most males are tuskless 'maknas'.",
        "wildlife_biodiversity",
    ),
    (
        "Where can you see sloth bears in Sri Lanka?",
        "The endemic Sri Lankan sloth bear (Melursus ursinus inornatus) inhabits dry-zone lowland forests and is best spotted in Yala National Park, Wilpattu National Park, and Wasgamuwa National Park, especially when palu trees fruit around May–July.",
        "wildlife_biodiversity",
    ),
    (
        "Why is the Knuckles Mountain Range ecologically special?",
        "Part of the Central Highlands UNESCO World Heritage Site, the Knuckles Conservation Forest spans elevations from lowland dry forest to misty cloud forest, harboring dozens of micro-endemic lizards, frogs, freshwater crabs, and orchids found nowhere else on Earth.",
        "wildlife_biodiversity",
    ),
    (
        "Where are sea turtles most commonly seen nesting in Sri Lanka?",
        "Five of the world's seven marine turtle species—green, olive ridley, hawksbill, loggerhead, and leatherback—nest along Sri Lanka's southern and eastern beaches, notably at Rekawa Beach (near Tangalle), Kosgoda, and Bundala.",
        "wildlife_biodiversity",
    ),
    (
        "Are there wild tigers or lions living in Sri Lanka's national parks?",
        "No. Despite the lion on Sri Lanka's national flag, neither wild lions nor wild tigers live in Sri Lanka. The island's apex wild feline predator is the endemic Sri Lankan leopard (Panthera pardus kotiya).",
        "wildlife_biodiversity",
    ),
    (
        "Is Yala National Park larger than Wilpattu National Park?",
        "No. Wilpattu National Park (about 1,317 sq km) in northwestern Sri Lanka is Sri Lanka's largest national park, larger than Yala National Park (about 979 sq km) in the southeast.",
        "wildlife_biodiversity",
    ),

    # --- People, Languages & Society ---
    (
        "What is the literacy rate of Sri Lanka compared to South Asia?",
        "Thanks to universal free education introduced in 1945 by Dr. C. W. W. Kannangara, Sri Lanka maintains an adult literacy rate above 92%—one of the highest in South Asia and the developing world.",
        "people_languages_society",
    ),
    (
        "What are Sri Lanka's major ethnic communities?",
        "Sri Lanka is a multi-ethnic society comprising the Sinhalese (~75%), Sri Lankan Tamils (~11%), Sri Lankan Moors / Muslims (~9%), Hill-Country / Indian Tamils (~4%), and smaller communities including Burghers, Sri Lankan Malays, and the indigenous Vedda people.",
        "people_languages_society",
    ),
    (
        "Who was Sanath Jayasuriya and how did he change ODI cricket in 1996?",
        "Sanath Jayasuriya was an explosive Sri Lankan opening batter and all-rounder who, alongside Romesh Kaluwitharana during the 1996 Cricket World Cup, revolutionized One Day International cricket by attacking bowlers aggressively during the first 15 fielding-restriction overs, earning Player of the Tournament.",
        "people_languages_society",
    ),
    (
        "Who was Mahela Jayawardene in Sri Lankan cricket?",
        "Mahela Jayawardene is one of Sri Lanka's finest batters and captains, scoring over 11,800 Test runs and 12,600 ODI runs, sharing a world-record 624-run Test partnership with Kumar Sangakkara, and helping Sri Lanka win the 2014 ICC World Twenty20.",
        "people_languages_society",
    ),
    (
        "Is English the sole official language of Sri Lanka?",
        "No. Under Sri Lanka's Constitution (13th Amendment), Sinhala and Tamil are the official and national languages, while English is designated as the link language.",
        "people_languages_society",
    ),
    (
        "Did Sri Lanka win the 1996 Cricket World Cup by beating India in the final?",
        "No. Sri Lanka beat India in the semifinal in Kolkata, and then defeated Australia by 7 wickets in the final in Lahore on 17 March 1996 (with Aravinda de Silva scoring an unbeaten 107).",
        "people_languages_society",
    ),

    # --- Economy, Governance & Symbols ---
    (
        "What is the role of the Port of Colombo in Sri Lanka's economy?",
        "Positioned along the main East-West Indian Ocean shipping lane, the Port of Colombo is South Asia's busiest container transshipment hub, handling millions of TEUs annually for cargo bound for India, East Africa, Europe, and East Asia.",
        "economy_governance_symbols",
    ),
    (
        "What are Sri Lanka's main sources of foreign exchange earnings?",
        "Sri Lanka's primary foreign-exchange earners are apparel and textile exports, remittances from overseas Sri Lankan workers, tourism, Ceylon tea, rubber and spice exports (cinnamon, pepper, cloves), IT/BPM services, gemstones, and maritime port services.",
        "economy_governance_symbols",
    ),
    (
        "How does Sri Lanka's semi-presidential government divide power?",
        "Under the 1978 Constitution, Sri Lanka is a unitary semi-presidential republic: the directly elected Executive President serves as head of state, head of government, and commander-in-chief, while the Prime Minister and Cabinet of Ministers are drawn from and accountable to the 225-member unicameral Parliament.",
        "economy_governance_symbols",
    ),
    (
        "What did the 17th and 18th Amendments to Sri Lanka's Constitution do?",
        "The Seventeenth Amendment (2001) established the Constitutional Council and independent commissions (Election, Police, Public Service, Judiciary) to curb politicization. The Eighteenth Amendment (2010) repealed the Constitutional Council and abolished the two-term presidential limit—both of which were later restored by the Nineteenth Amendment (2015).",
        "economy_governance_symbols",
    ),
    (
        "What is the currency of Sri Lanka and what subunit does it divide into?",
        "Sri Lanka's currency is the Sri Lankan rupee (ISO code LKR, symbol Rs or රු), issued by the Central Bank of Sri Lanka and subdivided into 100 cents.",
        "economy_governance_symbols",
    ),
    (
        "Does the Lion Flag have only a maroon background with no stripes for minorities?",
        "No. Along with the maroon/crimson field featuring the golden lion and four bo leaves representing the Sinhalese and Buddhist heritage, the Sri Lankan Lion Flag includes two vertical stripes on the hoist side: teal-green representing Muslims and saffron-orange representing Tamils.",
        "economy_governance_symbols",
    ),
    (
        "Was Sri Lanka's national anthem written by Rabindranath Tagore?",
        "No. Sri Lanka's national anthem, 'Sri Lanka Matha', was written and composed in 1940 by Sri Lankan musician Ananda Samarakoon (who had studied at Tagore's Santiniketan), and was officially adopted in 1951.",
        "economy_governance_symbols",
    ),
    (
        "Are Sri Lankan Members of Parliament elected by single-member first-past-the-post constituencies today?",
        "No. Sri Lanka used first-past-the-post from 1947 to 1977, but since the 1978 Constitution (first used in 1989), Parliament has been elected via proportional representation across 22 multi-member electoral districts (196 seats) plus 29 national-list seats.",
        "economy_governance_symbols",
    ),
]


def _build_structured_qa() -> List[Tuple[str, str, str]]:
    out: List[Tuple[str, str, str]] = list(HANDCRAFTED_QA)

    # Province & District structured Q&As
    for prov, capital, districts, desc in PROVINCES_TABLE:
        dist_str = ", ".join(districts[:-1]) + f", and {districts[-1]}" if len(districts) > 1 else districts[0]
        out.append((
            f"What is the capital and which districts belong to Sri Lanka's {prov}?",
            f"The provincial capital of Sri Lanka's {prov} is {capital}. It comprises {len(districts)} administrative districts: {dist_str}. It is {desc}.",
            "geography_climate",
        ))
        for d in districts:
            out.append((
                f"Which province of Sri Lanka is {d} District located in?",
                f"{d} District is located in Sri Lanka's {prov}, whose provincial capital is {capital}. The province includes {dist_str}.",
                "geography_climate",
            ))

    # UNESCO site structured Q&As
    for name, kind, year, loc, desc in UNESCO_SITES_TABLE:
        out.append((
            f"When was {name} inscribed as a UNESCO World Heritage Site and why is it significant?",
            f"{name} (located in {loc}) was inscribed as a {kind} UNESCO World Heritage Site in {year}. It is celebrated as {desc}.",
            "unesco_landmarks",
        ))

    return out


CURATED_QA_BANK: List[Tuple[str, str, str]] = _build_structured_qa()

# =============================================================================
# CURATED HARD-NEGATIVE DPO SWAPS: (prompt, chosen, rejected, pillar)
# Directly targets entity swaps, date confusions, and false-premise sycophancy!
# =============================================================================
CURATED_DPO_SWAPS: List[Tuple[str, str, str, str]] = [
    # --- Governance & Modern Politics Swaps ---
    (
        "Who is the current president of Sri Lanka?",
        "As of December 2026, the President of Sri Lanka is Anura Kumara Dissanayake, leader of the National People's Power (NPP) and JVP. He won the September 2024 presidential election and took office in September 2024.",
        "The current President of Sri Lanka is Ranil Wickremesinghe of the United National Party, who took office in July 2022 after Gotabaya Rajapaksa resigned.",
        "economy_governance_symbols",
    ),
    (
        "Who is the current prime minister of Sri Lanka?",
        "As of December 2026, the Prime Minister of Sri Lanka is Dr. Harini Amarasuriya of the National People's Power (NPP). She was appointed on 24 September 2024 and reappointed on 18 November 2024 after the parliamentary election.",
        "The current Prime Minister of Sri Lanka is Dinesh Gunawardena, who was appointed in July 2022 and continues to lead the cabinet.",
        "economy_governance_symbols",
    ),
    (
        "Who was the very first president of Sri Lanka?",
        "William Gopallawa was the first President of Sri Lanka, taking office on 22 May 1972 when Ceylon became a republic and serving as ceremonial head of state until 4 February 1978. J. R. Jayewardene later became the first executive President in 1978.",
        "J. R. Jayewardene was the very first President of Sri Lanka, taking office when Ceylon became a republic in 1972.",
        "economy_governance_symbols",
    ),
    (
        "Who was Sri Lanka's first executive president?",
        "J. R. Jayewardene of the United National Party became Sri Lanka's first executive President on 4 February 1978 under the Second Amendment to the 1972 Constitution, serving until 2 January 1989.",
        "William Gopallawa was Sri Lanka's first executive President, serving with full executive authority from May 1972 to February 1978.",
        "economy_governance_symbols",
    ),
    (
        "Was Sirimavo Bandaranaike Sri Lanka's first female president?",
        "No. Sirimavo Bandaranaike was never President of Sri Lanka; she served three terms as Prime Minister (1960–1965, 1970–1977, 1994–2000) and was the world's first female prime minister. Her daughter Chandrika Bandaranaike Kumaratunga was Sri Lanka's first female President (1994–2005).",
        "Yes, Sirimavo Bandaranaike became Sri Lanka's first female President in 1960 and served two terms as head of state.",
        "colonial_modern_history",
    ),
    (
        "When did Maithripala Sirisena take office as President of Sri Lanka?",
        "Maithripala Sirisena took office as President of Sri Lanka on 9 January 2015 after defeating incumbent Mahinda Rajapaksa in the 8 January 2015 election, and served until 19 November 2019.",
        "Maithripala Sirisena took office as President of Sri Lanka in November 2015 and served until November 2019.",
        "economy_governance_symbols",
    ),
    (
        "How many seats did the NPP win in the November 2024 Sri Lankan parliamentary election?",
        "In the 14 November 2024 parliamentary election, the National People's Power (NPP) won 159 out of 225 seats (61.56% of the vote), securing a historic two-thirds supermajority and winning 21 of 22 electoral districts.",
        "In the November 2024 parliamentary election, the National People's Power (NPP) won 145 out of 225 seats, falling short of a two-thirds majority.",
        "colonial_modern_history",
    ),
    (
        "How was the September 2024 Sri Lankan presidential election decided?",
        "Because no candidate crossed 50% in the first count (Anura Kumara Dissanayake led with 42.31% over Sajith Premadasa's 32.76% and Ranil Wickremesinghe's 17.27%), Sri Lanka held its first-ever second-preference count, which Dissanayake won with 55.89% to Premadasa's 44.11%.",
        "Anura Kumara Dissanayake won outright on the first count with over 55% of first-preference votes, avoiding a second-preference count.",
        "colonial_modern_history",
    ),
    (
        "How do the 19th and 20th Amendments to Sri Lanka's Constitution differ?",
        "The Nineteenth Amendment (2015) curtailed executive presidential powers, restored the two-term limit, shortened the term to five years, and re-established the Constitutional Council. The Twentieth Amendment (2020) reversed most of the 19th Amendment and restored sweeping presidential powers.",
        "The Nineteenth Amendment (2015) expanded presidential powers and abolished term limits, while the Twentieth Amendment (2020) curtailed executive authority and restored the Constitutional Council.",
        "economy_governance_symbols",
    ),
    (
        "What did the 21st Amendment of 2022 and 22nd Amendment of 2026 do?",
        "The Twenty-First Amendment (31 October 2022) reversed most of the Twentieth Amendment, curbed presidential powers, restored independent commissions, and barred dual citizens from contesting elections. The Twenty-Second Amendment (25 September 2026) extended the tenure of the Chief Justice and superior court judges by two years.",
        "The Twenty-First Amendment abolished the executive presidency entirely in 2022, and the Twenty-Second Amendment extended the presidential term back to six years in 2026.",
        "economy_governance_symbols",
    ),
    (
        "Did Sri Lanka become a republic on February 4, 1948?",
        "No. On 4 February 1948, Ceylon gained independence from Britain as a Dominion within the Commonwealth. It became the sovereign Republic of Sri Lanka—officially changing its name from Ceylon—on 22 May 1972.",
        "Yes, Ceylon became the Republic of Sri Lanka on 4 February 1948 and immediately adopted an executive presidency.",
        "colonial_modern_history",
    ),
    (
        "Who was President of Sri Lanka when the civil war ended in May 2009?",
        "Mahinda Rajapaksa was President of Sri Lanka from 19 November 2005 to 9 January 2015 and declared military victory over the LTTE in Parliament on 19 May 2009.",
        "Gotabaya Rajapaksa was President of Sri Lanka when the civil war ended in May 2009.",
        "colonial_modern_history",
    ),
    (
        "Which Sri Lankan president was assassinated in office in 1993?",
        "President Ranasinghe Premadasa was assassinated on 1 May 1993 by an LTTE suicide bomber at a May Day rally in Colombo. Prime Minister D. B. Wijetunga succeeded him.",
        "President J. R. Jayewardene was assassinated in Colombo in May 1993 and was succeeded by Chandrika Kumaratunga.",
        "colonial_modern_history",
    ),
    (
        "Who is the Leader of the Opposition in Sri Lanka after the 2024 general election?",
        "Sajith Premadasa, leader of the Samagi Jana Balawegaya (SJB, which won 40 seats in November 2024), serves as Leader of the Opposition in Parliament.",
        "Ranil Wickremesinghe of the UNP serves as Leader of the Opposition in Sri Lanka's Parliament after winning 40 seats in 2024.",
        "economy_governance_symbols",
    ),
    (
        "How did Ranil Wickremesinghe become President in July 2022?",
        "After Gotabaya Rajapaksa fled the country and resigned during the Aragalaya protests, Prime Minister Ranil Wickremesinghe became acting President and was elected President by Parliament on 20 July 2022 by 134 votes to 82 over Dullas Alahapperuma.",
        "Ranil Wickremesinghe won a nationwide direct presidential election in July 2022 with over 52% of the popular vote.",
        "economy_governance_symbols",
    ),

    # --- Ancient & Medieval History Swaps ---
    (
        "Who built Sigiriya Rock Fortress?",
        "King Kashyapa I (reigned 477–495 CE) built Sigiriya Rock Fortress in the 5th century CE as his royal citadel and palace in the Matale District.",
        "King Dutugamunu built Sigiriya Rock Fortress in the 2nd century BCE after defeating King Elara.",
        "ancient_medieval_history",
    ),
    (
        "Who built the Ruwanwelisaya stupa in Anuradhapura?",
        "King Dutugamunu (reigned 161–137 BCE) commissioned the colossal Ruwanwelisaya stupa (Mahathupa) in Anuradhapura after reunifying the kingdom.",
        "King Parakramabahu I built the Ruwanwelisaya stupa in Polonnaruwa during the 12th century CE.",
        "ancient_medieval_history",
    ),
    (
        "Who built the Parakrama Samudra reservoir?",
        "King Parakramabahu I (reigned 1153–1186 CE) of the Polonnaruwa Kingdom constructed the vast Parakrama Samudra ('Sea of Parakrama') reservoir.",
        "King Kashyapa I built the Parakrama Samudra reservoir in Anuradhapura during the 5th century CE.",
        "ancient_medieval_history",
    ),
    (
        "Who built the 122-meter Jetavanaramaya stupa and Minneriya Tank?",
        "King Mahasena (reigned 274–301 CE) of Anuradhapura commissioned both the massive Jetavanaramaya stupa and the great Minneriya reservoir.",
        "King Devanampiya Tissa built Jetavanaramaya and Minneriya Tank in the 3rd century BCE.",
        "ancient_medieval_history",
    ),
    (
        "Which ancient Sri Lankan kingdom lasted the longest?",
        "The Anuradhapura Kingdom lasted the longest—roughly 1,400 years from 377 BCE until 1017 CE—far outlasting Polonnaruwa (1055–1232 CE) and Kandy (1469–1815 CE).",
        "The Kingdom of Kandy lasted the longest, ruling Sri Lanka continuously for over 1,400 years.",
        "ancient_medieval_history",
    ),
    (
        "What was the function of the bisokotuwa in ancient Sri Lankan reservoirs?",
        "The bisokotuwa (valve pit) was an ingenious stone-lined cistern built inside earthen reservoir dams to regulate water pressure and safely control irrigation outflow without eroding the dam.",
        "The bisokotuwa was a royal pleasure pavilion built atop the Sigiriya rock summit for Queen Anula.",
        "ancient_medieval_history",
    ),
    (
        "Who wrote the Mahavamsa and in what language?",
        "The Buddhist monk Mahanama composed the Mahavamsa in Pali around the 5th century CE at the Mahavihara monastery in Anuradhapura.",
        "King Dutugamunu wrote the Mahavamsa in Sanskrit during the 2nd century BCE.",
        "ancient_medieval_history",
    ),
    (
        "Who defeated Chola rule in 1070 CE to establish the Polonnaruwa Kingdom?",
        "King Vijayabahu I (originally Prince Kitti) led a protracted resistance campaign that expelled Chola forces in 1070 CE and established Polonnaruwa as the capital.",
        "King Dutugamunu expelled Chola forces in 1070 CE and founded Polonnaruwa.",
        "ancient_medieval_history",
    ),
    (
        "Who was the last king of the Kingdom of Kandy?",
        "Sri Vikrama Rajasinha (reigned 1798–1815) was the last king of Kandy, deposed when the British annexed the kingdom under the Kandyan Convention of March 1815.",
        "King Parakramabahu VI was the last king of Kandy before Portuguese forces annexed it in 1815.",
        "ancient_medieval_history",
    ),

    # --- Geography & Climate Swaps ---
    (
        "What is the highest mountain in Sri Lanka?",
        "Pidurutalagala (also known as Mount Pedro) near Nuwara Eliya is the highest mountain in Sri Lanka at 2,524 meters (8,281 feet). Sri Pada (Adam's Peak) is lower at 2,243 meters.",
        "Sri Pada (Adam's Peak) is the highest mountain in Sri Lanka at 2,524 meters above sea level.",
        "geography_climate",
    ),
    (
        "What is Sri Lanka's official capital?",
        "Sri Lanka has two capitals: Sri Jayawardenepura Kotte is the official administrative and legislative capital where Parliament sits, while Colombo is the commercial, financial, and judicial capital.",
        "Colombo is the sole official, legislative, and administrative capital of Sri Lanka where Parliament is located.",
        "geography_climate",
    ),
    (
        "What is the longest river in Sri Lanka?",
        "The Mahaweli River is the longest river in Sri Lanka at approximately 335 kilometers (208 miles), flowing from the central highlands northeast into Trincomalee Bay.",
        "The Kelani River is the longest river in Sri Lanka at roughly 335 kilometers.",
        "geography_climate",
    ),
    (
        "What is the tallest waterfall in Sri Lanka?",
        "Bambarakanda Falls in the Badulla District is Sri Lanka's tallest waterfall at 263 meters (863 feet), taller than Diyaluma Falls (220 meters).",
        "Diyaluma Falls is Sri Lanka's tallest waterfall at 263 meters.",
        "geography_climate",
    ),
    (
        "How big is Sri Lanka and where does it rank globally by area?",
        "Sri Lanka covers about 65,610 square kilometers (25,332 square miles), making it roughly the 120th largest country in the world by area—similar in size to Ireland.",
        "Sri Lanka covers about 65,610 square kilometers, making it the 47th largest country in the world by area.",
        "geography_climate",
    ),
    (
        "How many provinces and districts does Sri Lanka have?",
        "Sri Lanka is divided into 9 provinces and 25 administrative districts.",
        "Sri Lanka is divided into 7 provinces and 22 administrative districts.",
        "geography_climate",
    ),
    (
        "When do Sri Lanka's southwest and northeast monsoons occur?",
        "The southwest (Yala) monsoon brings rain to southern and western Sri Lanka from May to September, while the northeast (Maha) monsoon brings rain to northern and eastern Sri Lanka from December to February.",
        "The southwest (Yala) monsoon occurs from December to February, while the northeast (Maha) monsoon occurs from May to September.",
        "geography_climate",
    ),

    # --- Cuisine & Food Swaps ---
    (
        "Why do Sri Lankans love kothu?",
        "Sri Lankans love kothu (also spelled kottu or kottu roti) because it is the island's ultimate late-night savory street food—chopped godamba flatbread stir-fried on a sizzling iron griddle with eggs, vegetables, spices, curry gravy, and optional chicken, beef, seafood, or cheese, made with an unmistakable rhythmic clatter of metal blades.",
        "Sri Lankans love kothu because it is sweet ceremonial coconut-milk rice cut into diamond wedges and served on New Year morning with jaggery.",
        "cuisine_food",
    ),
    (
        "What is the difference between kothu roti and kiribath?",
        "Kothu (or kottu) roti is savory evening street food made by chopping godamba flatbread on a hot iron griddle with vegetables, eggs, curry gravy, and optional meat or cheese. Kiribath is ceremonial coconut-milk rice cut into diamond wedges and served with lunu miris or jaggery for New Year and auspicious mornings.",
        "Kothu roti and kiribath are regional names for the exact same Sri Lankan coconut-milk rice dish.",
        "cuisine_food",
    ),
    (
        "What gives southern Sri Lankan Ambul Thiyal fish curry its sour flavor?",
        "Southern Sri Lankan Ambul Thiyal gets its dark, tangy, preservative flavor from dried goraka (garcinia) pulp combined with cracked black pepper, cooked dry without coconut milk.",
        "Ambul Thiyal gets its creamy tangy flavor from thick coconut milk, tamarind paste, and tomatoes.",
        "cuisine_food",
    ),
    (
        "What is lamprais in Sri Lankan cuisine?",
        "Lamprais is a Dutch-Burgher festive meal of stock-cooked rice, mixed meat curry, frikkadels, eggplant moju, blachan, and seeni sambol wrapped and baked inside a banana leaf.",
        "Lamprais is a crisp, bowl-shaped fermented rice-flour pancake cooked in a rounded pan and topped with a fried egg.",
        "cuisine_food",
    ),
    (
        "Who planted Sri Lanka's first commercial tea estate and when?",
        "Scottish planter James Taylor established Sri Lanka's first commercial tea plantation in 1867 at Loolecondera Estate near Kandy.",
        "Sir Thomas Lipton planted Sri Lanka's first tea bushes in 1815 in Galle.",
        "cuisine_food",
    ),

    # --- Culture, Arts & Festivals Swaps ---
    (
        "When is the Kandy Esala Perahera held?",
        "The Kandy Esala Perahera is held annually in July or August during the lunar month of Esala to honor the Sacred Tooth Relic at Sri Dalada Maligawa.",
        "The Kandy Esala Perahera is held in April to celebrate the Sinhala and Tamil New Year.",
        "culture_arts_festivals",
    ),
    (
        "Which coastal town is famous for traditional wooden Kolam, Sanni, and Raksha masks?",
        "Ambalangoda on Sri Lanka's southwest coast is renowned for carving traditional Kolam, Sanni, and Raksha masks from lightweight kaduru wood.",
        "Trincomalee on the northeast coast is Sri Lanka's traditional center for carving kaduru-wood Kolam and Sanni masks.",
        "culture_arts_festivals",
    ),
    (
        "Who pioneered Tropical Modernism and designed Sri Lanka's Parliament at Kotte?",
        "Sri Lankan architect Geoffrey Bawa pioneered Tropical Modernism and designed Sri Lanka's iconic lakeside Parliament complex at Sri Jayawardenepura Kotte.",
        "Martin Wickramasinghe pioneered Tropical Modernism and designed Sri Lanka's Parliament building.",
        "culture_arts_festivals",
    ),
    (
        "Which Sri Lankan writer won the 2022 Booker Prize?",
        "Shehan Karunatilaka won the 2022 Booker Prize for his novel The Seven Moons of Maali Almeida.",
        "Martin Wickramasinghe won the 2022 Booker Prize for his novel Gamperaliya.",
        "culture_arts_festivals",
    ),

    # --- Religions & Philosophy Swaps ---
    (
        "Where were the Buddhist Pali Canon scriptures first written down?",
        "The Buddhist Pali Canon (Tipitaka) was first committed to writing in the 1st century BCE at Aluvihara Rock Temple in Matale during the reign of King Valagamba.",
        "The Pali Canon was first written down at Sri Dalada Maligawa in Kandy during the 16th century.",
        "religions_philosophy",
    ),
    (
        "Who introduced Buddhism to Sri Lanka in the 3rd century BCE?",
        "Arahat Mahinda, son of Indian Emperor Ashoka, introduced Buddhism to King Devanampiya Tissa at Mihintale in the 3rd century BCE; his sister Sanghamitta later brought the sacred Bodhi tree sapling.",
        "Emperor Ashoka personally sailed to Galle in the 1st century CE to introduce Buddhism to King Kashyapa.",
        "religions_philosophy",
    ),
    (
        "Where is the Jaya Sri Maha Bodhi tree located and when was it planted?",
        "The Jaya Sri Maha Bodhi is located in Anuradhapura and was planted in 288 BCE from a sapling of the original Bodhi tree in Bodh Gaya, making it the oldest living human-planted tree with a known date.",
        "The Jaya Sri Maha Bodhi is located inside Kandy's Royal Botanic Gardens and was planted in 1815.",
        "religions_philosophy",
    ),
    (
        "Where is Nallur Kandaswamy Kovil located?",
        "Nallur Kandaswamy Kovil, one of Sri Lanka's most prominent Hindu temples dedicated to Lord Murugan, is located in Nallur, Jaffna in the Northern Province.",
        "Nallur Kandaswamy Kovil is located in Colombo's Pettah district.",
        "religions_philosophy",
    ),

    # --- UNESCO & Landmarks Swaps ---
    (
        "How many UNESCO World Heritage Sites does Sri Lanka have?",
        "Sri Lanka has 8 UNESCO World Heritage Sites in total: 6 cultural sites (Anuradhapura, Polonnaruwa, Sigiriya, Kandy, Galle Fort, Dambulla Cave Temple) and 2 natural sites (Sinharaja Forest Reserve and the Central Highlands).",
        "Sri Lanka has 12 UNESCO World Heritage Sites, including the Colombo Lotus Tower and Yala National Park.",
        "unesco_landmarks",
    ),
    (
        "What three protected areas make up the Central Highlands UNESCO World Heritage Site?",
        "The Central Highlands natural World Heritage Site (inscribed 2010) comprises Peak Wilderness Protected Area, Horton Plains National Park, and the Knuckles Conservation Forest.",
        "The Central Highlands UNESCO Site consists of Yala National Park, Wilpattu National Park, and Sinharaja Forest Reserve.",
        "unesco_landmarks",
    ),
    (
        "What is remarkable about the construction of the Nine Arch Bridge near Ella?",
        "Completed in 1921 at Demodara near Ella, the Nine Arch Bridge is famous for being constructed entirely of stone, brick, and cement without any steel.",
        "The Nine Arch Bridge near Ella was built in 1978 using prefabricated Japanese steel girders.",
        "unesco_landmarks",
    ),

    # --- Wildlife & Biodiversity Swaps ---
    (
        "Why is Wilpattu National Park named Wilpattu?",
        "Wilpattu National Park—Sri Lanka's largest and oldest national park—is named after its distinctive natural sand-rimmed rainwater lakes called 'villus' (from 'willu-pattu', meaning Land of Lakes).",
        "Wilpattu National Park is named after a Sinhala word meaning 'valley of elephants' in southern Sri Lanka.",
        "wildlife_biodiversity",
    ),
    (
        "Which Sri Lankan national park is famous for the highest leopard density?",
        "Yala National Park in southeastern Sri Lanka (especially Block 1) is famous worldwide for one of the highest densities of the endemic Sri Lankan leopard.",
        "Horton Plains National Park is famous for having the highest density of Sri Lankan leopards and elephants.",
        "wildlife_biodiversity",
    ),
    (
        "What is the official national bird of Sri Lanka?",
        "The endemic Sri Lankan junglefowl (Gallus lafayettii) is the official national bird of Sri Lanka.",
        "The Indian peafowl (peacock) is the official national bird of Sri Lanka.",
        "wildlife_biodiversity",
    ),
    (
        "What is The Gathering at Minneriya National Park?",
        "The Gathering is an annual dry-season wildlife spectacle between July and October when hundreds of wild Asian elephants congregate on the lush grasslands exposed around Minneriya and Kaudulla reservoirs.",
        "The Gathering is a winter whale migration off Galle Fort occurring every January.",
        "wildlife_biodiversity",
    ),

    # --- People, Languages & Society Swaps ---
    (
        "What is the official national sport of Sri Lanka?",
        "Volleyball is Sri Lanka's official national sport (declared in 1991), even though cricket is the most popular and widely followed sport in the country.",
        "Cricket is Sri Lanka's official national sport, declared after the 1996 World Cup victory.",
        "people_languages_society",
    ),
    (
        "Which team did Sri Lanka defeat in the 1996 Cricket World Cup final?",
        "Sri Lanka defeated Australia by 7 wickets in the 1996 Cricket World Cup final in Lahore under captain Arjuna Ranatunga, with Aravinda de Silva scoring an unbeaten 107.",
        "Sri Lanka defeated India by 7 wickets in the 1996 Cricket World Cup final in Colombo.",
        "people_languages_society",
    ),
    (
        "How many Test wickets did Muttiah Muralitharan take?",
        "Muttiah Muralitharan took a world-record 800 Test wickets (along with 534 ODI wickets) during his international career for Sri Lanka.",
        "Muttiah Muralitharan took 708 Test wickets during his international career for Sri Lanka.",
        "people_languages_society",
    ),
    (
        "Who championed Sri Lanka's 1945 Free Education Act?",
        "Dr. C. W. W. Kannangara, widely revered as the Father of Free Education in Sri Lanka, championed the 1945 Free Education Act and established Central Schools.",
        "D. S. Senanayake introduced the Free Education Act in 1972 when Sri Lanka became a republic.",
        "people_languages_society",
    ),
    (
        "What constitutional roles do Sinhala, Tamil, and English hold in Sri Lanka?",
        "Under the Thirteenth Amendment, Sinhala and Tamil are Sri Lanka's official and national languages, while English is constitutionally recognized as the link language.",
        "Sinhala is the sole official language of Sri Lanka, while Tamil and English have no constitutional status.",
        "people_languages_society",
    ),

    # --- Economy & Symbols Swaps ---
    (
        "What do the green and saffron vertical stripes on the Sri Lankan flag represent?",
        "On the hoist side of the Sri Lankan Lion Flag, the teal-green stripe represents the Muslim community and the saffron-orange stripe represents the Tamil community, alongside the maroon field representing the Sinhalese.",
        "The green stripe represents Sri Lanka's rainforests and the orange stripe represents Ceylon tea exports.",
        "economy_governance_symbols",
    ),
    (
        "Who composed Sri Lanka's national anthem, Sri Lanka Matha?",
        "Sri Lankan composer Ananda Samarakoon wrote and composed 'Sri Lanka Matha' in 1940, and it was officially adopted as the national anthem in 1951.",
        "Rabindranath Tagore composed 'Sri Lanka Matha' in 1948 for Ceylon's independence ceremony.",
        "economy_governance_symbols",
    ),
    (
        "Which Sri Lankan city is famous as the 'City of Gems'?",
        "Ratnapura in Sabaragamuwa Province is famous as Sri Lanka's 'City of Gems', the center of Ceylon blue sapphire and gemstone mining.",
        "Galle in Southern Province is famous as Sri Lanka's 'City of Gems'.",
        "economy_governance_symbols",
    ),
    (
        "What is Sri Lanka's official national flower and national tree?",
        "Sri Lanka's official national flower is the Blue Water Lily (Nil Manel, Nymphaea nouchali), and its official national tree is the Ceylon Ironwood (Na tree, Mesua ferrea).",
        "Sri Lanka's official national flower is the lotus and its national tree is the coconut palm.",
        "economy_governance_symbols",
    ),
]

# V3 Expansion: reverse-angle Gold Q&As, anti-sycophancy traps & anti-CJK DPO pairs
from v3_knowledge_expansion import V3_EXTRA_DPO_SWAPS, V3_EXTRA_QA  # noqa: E402

CURATED_QA_BANK.extend(V3_EXTRA_QA)
CURATED_DPO_SWAPS.extend(V3_EXTRA_DPO_SWAPS)


if __name__ == "__main__":
    print(f"CURATED_QA_BANK  : {len(CURATED_QA_BANK)} verified Q&A items")
    print(f"CURATED_DPO_SWAPS: {len(CURATED_DPO_SWAPS)} curated hard-negative DPO swaps")
