#!/usr/bin/env python3
"""
V4 High-Density Knowledge Expansion Bank (100% self-contained, zero external APIs).

Upgrades for V4:
  - Crisp 1–2 sentence front-loaded Gold Q&As heavily reinforcing the 6 pillars
    that accounted for 68/83 failures in V3-4B:
      unesco_landmarks, religions_philosophy, cuisine_food, wildlife_biodiversity,
      people_languages_society, culture_arts_festivals
    plus geography_climate, ancient_medieval_history, colonial_modern_history,
    and economy_governance_symbols.
  - Strict consistency with sri_lanka_politics_sft.jsonl on the 21st Amendment
    (Oct 2022 Constitutional Council / presidential curbs) vs 22nd Amendment
    (25 Sept 2026 extending Chief Justice & superior court judges' tenure by 2 yrs).
  - DE-POISONED V3_EXTRA_DPO_SWAPS: NO 1-word canonical Sri Lankan entity swaps!
    Every `rejected` is a sycophantic agreement, fabricated/foreign name, swapped
    monsoon window, or CJK text.
"""

from __future__ import annotations

from typing import List, Tuple

V3_EXTRA_QA: List[Tuple[str, str, str]] = [
    # ==================== UNESCO & LANDMARKS (HEAVY V4 BOOST) ====================
    ("List all 8 UNESCO World Heritage Sites in Sri Lanka grouped by type and year.", "Sri Lanka has 8 UNESCO World Heritage Sites: 6 Cultural (Anuradhapura 1982, Polonnaruwa 1982, Sigiriya 1982, Kandy 1988, Galle Fort 1988, Dambulla Cave Temple 1991) and 2 Natural (Sinharaja Forest Reserve 1988, Central Highlands of Sri Lanka 2010).", "unesco_landmarks"),
    ("Which two sites are Sri Lanka's Natural UNESCO World Heritage Sites?", "Sri Lanka's two Natural UNESCO World Heritage Sites are Sinharaja Forest Reserve (inscribed 1988) and the Central Highlands of Sri Lanka (inscribed 2010). Pinnawala is an elephant orphanage, not a UNESCO site or national park.", "unesco_landmarks"),
    ("What three protected areas form the Central Highlands UNESCO site?", "Inscribed in 2010, the Central Highlands of Sri Lanka serial Natural site consists of Peak Wilderness Protected Area, Horton Plains National Park, and the Knuckles Conservation Forest.", "unesco_landmarks"),
    ("Describe the Gal Vihara shrine in Polonnaruwa.", "Commissioned by King Parakramabahu I in the 12th century, Gal Vihara in Polonnaruwa features four colossal rock-cut granite Buddha statues: two seated, one standing with crossed arms, and a 14-meter reclining Buddha.", "unesco_landmarks"),
    ("What is the Mirror Wall at Sigiriya famous for?", "Sigiriya's polished plaster Mirror Wall (Kadapat Pavura) preserves centuries-old Sinhala visitor poems known as Sigiri Graffiti (Sigiri Kurutu Gee), dating from the 6th to 14th centuries and deciphered by Senarath Paranavitana.", "unesco_landmarks"),
    ("What is the Lotus Tower in Colombo and when did it open?", "Colombo's Lotus Tower (Nelum Kuluna), opened in 2019, stands 350 meters tall and is South Asia's tallest self-supported tower, shaped like a blooming lotus bud.", "unesco_landmarks"),
    ("Which stupa in Anuradhapura is a giant white bubble built by King Dutugamunu?", "Ruwanwelisaya in Anuradhapura is the colossal white bubble-shaped stupa (dagoba) commissioned by King Dutugamunu around 140 BCE. It holds sacred relics of the Buddha and stands apart from Mahasena's Jetavanaramaya.", "unesco_landmarks"),
    ("Which brick stupa in Anuradhapura stood ~122 meters tall under King Mahasena?", "Jetavanaramaya Stupa, built by King Mahasena (274–301 CE) in Anuradhapura using over 93 million baked bricks, originally rose about 122 meters—the tallest brick structure of the ancient world.", "unesco_landmarks"),
    ("What historic Colombo monument celebrates Sri Lanka's 1948 independence?", "Independence Memorial Hall (Independence Square) in Colombo's Cinnamon Gardens commemorates Ceylon's independence from Britain on 4 February 1948, inspired architecturally by Kandy's Magul Maduwa.", "unesco_landmarks"),
    ("Explain the Demodara Railway Loop in Badulla District.", "Built during the British colonial era near Ella in Badulla District, the Demodara Loop spirals 360 degrees around a hill and passes through a tunnel directly underneath Demodara railway station to climb the steep gradient.", "unesco_landmarks"),
    ("Why is the Nine Arch Bridge at Demodara famous?", "Located at Demodara near Ella in Badulla District and completed in 1921, the Nine Arch Bridge was built wholly of stone blocks, brick, and cement without structural steel.", "unesco_landmarks"),
    ("Describe Rangiri Dambulla Cave Temple's UNESCO highlights.", "Inscribed as a UNESCO Cultural site in 1991 in Matale District, Rangiri Dambulla Cave Temple features five main caves housing 153 Buddha statues and over 2,100 square meters of murals.", "unesco_landmarks"),
    ("What is the Polonnaruwa Vatadage?", "The Polonnaruwa Vatadage is a circular brick-and-stone relic house inside the Quadrangle of Polonnaruwa, prized for its concentric lotus pillars, moonstone carvings, and four guardian Buddha statues.", "unesco_landmarks"),
    ("Who founded the Archaeological Survey of Ceylon in 1890 and who deciphered Sigiri Graffiti?", "H. C. P. Bell became the first commissioner of the Archaeological Survey of Ceylon in 1890. Dr. Senarath Paranavitana became the first Sri Lankan commissioner (1940–1956) and deciphered the Sigiriya Mirror Wall graffiti.", "unesco_landmarks"),
    ("What Sri Lankan heritage traditions are on UNESCO's Intangible Cultural Heritage list?", "UNESCO inscribed Rukada Natya (traditional Sri Lankan string puppet drama) in 2018 and Dumbara Rata Kalala (traditional woven mats) in 2021.", "unesco_landmarks"),
    ("Who built Galle Dutch Fort and when was it UNESCO-listed?", "Portugal began fortifying Galle in 1588, and the Dutch East India Company (VOC) rebuilt it with massive granite ramparts in the 17th century. UNESCO listed Galle Fort in 1988.", "unesco_landmarks"),
    ("Is Pinnawala a national park or a UNESCO World Heritage Site?", "No. Pinnawala is a captive elephant orphanage in Kegalle District—not a wild national park and not a UNESCO World Heritage Site.", "unesco_landmarks"),
    ("Is Sinharaja inside the Central Highlands UNESCO site?", "No. Sinharaja Forest Reserve is a separate lowland rainforest UNESCO site inscribed in 1988. The Central Highlands site (2010) contains Peak Wilderness, Horton Plains, and Knuckles Conservation Forest.", "unesco_landmarks"),
    ("Was the Nine Arch Bridge built of steel in 1890?", "No. Completed in 1921 at Demodara near Ella, the Nine Arch Bridge contains no structural steel and was built of stone, brick, and cement.", "unesco_landmarks"),
    ("Does Sri Lanka have 12 or 15 UNESCO World Heritage Sites?", "No. Sri Lanka has exactly 8 UNESCO World Heritage Sites: 6 Cultural sites and 2 Natural sites.", "unesco_landmarks"),
    ("Is Colombo's Lotus Tower called the 128 Tower or Sky Tower?", "No. Opened in 2019 in Colombo, Sri Lanka's tallest self-supported tower is the Lotus Tower (Nelum Kuluna), standing 350 meters tall.", "unesco_landmarks"),
    ("Was Jaya Sri Maha Bodhi a brick stupa built by Dutugamunu?", "No. Jaya Sri Maha Bodhi is a sacred living Bo tree planted in 288 BCE. King Dutugamunu built the white Ruwanwelisaya stupa, and King Mahasena built the 122-meter Jetavanaramaya brick stupa.", "unesco_landmarks"),
    ("Was Gal Vihara located inside Dambulla caves?", "No. Gal Vihara is a 12th-century outdoor rock-cut granite Buddha shrine in Polonnaruwa commissioned by King Parakramabahu I.", "unesco_landmarks"),
    ("Is Independence Memorial Hall the old Royal Palace?", "No. Independence Memorial Hall stands in Colombo's Cinnamon Gardens (Colombo 7) as a columned pavilion modeled on Kandy's Magul Maduwa to honor 4 February 1948 independence.", "unesco_landmarks"),

    # ==================== RELIGIONS & PHILOSOPHY (HEAVY V4 BOOST) ====================
    ("What makes the Jaya Sri Maha Bodhi tree in Anuradhapura historically unique?", "Planted in 288 BCE in Anuradhapura during King Devanampiya Tissa's reign, the Jaya Sri Maha Bodhi was grown from a Bodhi tree sapling brought by Theri Sanghamitta and is the oldest documented human-planted tree.", "religions_philosophy"),
    ("Who introduced Buddhism to Sri Lanka and at which sacred hill?", "Arahat Mahinda, son of Indian Emperor Ashoka, introduced Theravada Buddhism to King Devanampiya Tissa at Mihintale on the Poson full moon in the 3rd century BCE.", "religions_philosophy"),
    ("Who brought the Sacred Bodhi sapling and founded Sri Lanka's Bhikkhuni order?", "Theri Sanghamitta, daughter of Emperor Ashoka and sister of Arahat Mahinda, brought the southern branch sapling of the Bodhi tree to Anuradhapura in 288 BCE and founded the order of Buddhist nuns.", "religions_philosophy"),
    ("Where and when was the Buddhist Pali Canon (Tipitaka) first written down?", "In the 1st century BCE during King Valagamba's reign, roughly 500 monks first wrote down the Pali Canon (Tipitaka) on ola palm leaves at Aluvihara Rock Cave Temple near Matale.", "religions_philosophy"),
    ("Why is Sri Pada (Adam's Peak) revered across four major religions?", "At 2,243 meters in Ratnapura District, Sri Pada's summit footprint is venerated by Buddhists as the Buddha's footprint, by Hindus as Lord Shiva's (Sivanoli Padam), and by Muslims and Christians as Adam's first step on Earth.", "religions_philosophy"),
    ("Which Hindu temple in Jaffna honors Lord Murugan with a golden-ochre gopuram?", "Nallur Kandaswamy Kovil in Jaffna is dedicated to Lord Murugan (Skanda) and is celebrated for its towering golden-ochre gopuram and 25-day annual festival.", "religions_philosophy"),
    ("Name the five ancient coastal Shiva temples (Pancha Ishwarams) of Sri Lanka.", "Sri Lanka's five Pancha Ishwarams are Koneswaram (Trincomalee), Naguleswaram (Keerimalai/Jaffna), Ketheeswaram (Mannar), Munneswaram (Chilaw), and Tondeswaram (Devinuwara).", "religions_philosophy"),
    ("Who carried the Sacred Tooth Relic from Kalinga to Sri Lanka?", "Princess Hemamala and Prince Dantha carried the Sacred Tooth Relic from Kalinga in the 4th century CE, hidden in Princess Hemamala's hair, during King Sirimeghavanna's reign. Today it resides in Sri Dalada Maligawa, Kandy.", "religions_philosophy"),
    ("Which shrine in Mannar is Sri Lanka's holiest Catholic pilgrimage sanctuary?", "The Shrine of Our Lady of Madhu in Mannar District is Sri Lanka's holiest Roman Catholic sanctuary, alongside the heritage of St. Joseph Vaz, canonized in Colombo in January 2015.", "religions_philosophy"),
    ("What is the Jami Ul-Alfar Mosque (Red Mosque) in Colombo?", "Completed in 1908 in Pettah, Colombo, Jami Ul-Alfar Mosque—known as the Red Mosque—is famous for its striking red-and-white striped Indo-Saracenic brickwork.", "religions_philosophy"),
    ("Who founded the Maha Bodhi Society and revived Sri Lankan Buddhism in the late 19th century?", "Anagarika Dharmapala founded the Maha Bodhi Society in 1891, working alongside American educator Henry Steel Olcott (who established Buddhist schools like Ananda College) to revive Sri Lankan Buddhism.", "religions_philosophy"),
    ("Why is Kataragama a unique pilgrimage center?", "Kataragama (Ruhunu Maha Kataragama Devalaya) in southeastern Sri Lanka is venerated simultaneously by Buddhists, Hindus (Lord Murugan), Muslims (Khizr Mosque), and the indigenous Vedda people.", "religions_philosophy"),
    ("What are Sri Lanka's approximate religious demographics?", "According to census figures, Sri Lanka is roughly 70.2% Theravada Buddhist, 12.6% Hindu, 9.7% Muslim, and 7.4% Christian (predominantly Roman Catholic).", "religions_philosophy"),
    ("What are Poya days in Sri Lanka?", "Poya days are Sri Lanka's 12 monthly full-moon public holidays observed by Buddhists for temple worship, meditation, and charitable observance; Vesak (May) and Poson (June) are the largest.", "religions_philosophy"),
    ("Was Siddhartha Gautama the son of Emperor Ashoka who arrived in Sri Lanka?", "No. Arahat Mahinda, son of Emperor Ashoka, brought Theravada Buddhism to King Devanampiya Tissa at Mihintale in the 3rd century BCE.", "religions_philosophy"),
    ("Is Pidurutalagala the multi-faith mountain with the sacred footprint?", "No. Sri Pada (Adam's Peak, 2,243 m) is the sacred footprint mountain revered by Buddhists, Hindus, Muslims, and Christians. Pidurutalagala (2,524 m) is the tallest peak, closed to pilgrimage.", "religions_philosophy"),
    ("Was the Pali Canon first written down at Mihintale or Kandy?", "No. The Pali Canon (Tipitaka) was first written down on ola palm leaves at Aluvihara Rock Cave Temple near Matale in the 1st century BCE.", "religions_philosophy"),
    ("Is Koneswaram in Jaffna dedicated to Lord Murugan?", "No. Koneswaram is an ancient Shiva temple in Trincomalee. Nallur Kandaswamy Kovil in Jaffna is the famous golden-gopuram temple dedicated to Lord Murugan.", "religions_philosophy"),
    ("Is the oldest human-planted tree called Atta Mahanama?", "No. It is the Jaya Sri Maha Bodhi in Anuradhapura, planted in 288 BCE from a sapling brought by Theri Sanghamitta.", "religions_philosophy"),

    # ==================== CUISINE & FOOD (HEAVY V4 BOOST) ====================
    ("What is kottu roti made from and where did it begin?", "Kottu roti is made by chopping flaky godamba roti flatbread on a hot iron griddle with eggs, vegetables, meat, and curry gravy using two metal blades. It originated in Batticaloa on the east coast.", "cuisine_food"),
    ("What is Ceylon cinnamon's botanical name and where is it native?", "True Ceylon cinnamon is Cinnamomum verum, native exclusively to Sri Lanka. It has thin fragile quills, a delicate floral aroma, and very low coumarin compared with thicker cassia bark.", "cuisine_food"),
    ("What is kiribath and when do Sri Lankans eat it?", "Kiribath is Sri Lanka's ceremonial coconut-milk rice cooked until rich and thick, pressed flat, and sliced into diamond wedges (keta). Families serve kiribath with lunu miris for Aluth Avurudu, weddings, and auspicious mornings.", "cuisine_food"),
    ("How do Sri Lankan hoppers (appa) differ from string hoppers (indi appa)?", "Hoppers (appa) are crisp-edged, bowl-shaped pancakes made from lightly fermented rice flour and coconut milk cooked in a curved pan. String hoppers (indi appa) are steamed flat nests of pressed rice-flour noodles.", "cuisine_food"),
    ("What souring spice defines southern Sri Lankan Fish Ambul Thiyal?", "Fish Ambul Thiyal gets its dark, tangy flavor and natural shelf life from dried goraka (Garcinia quaesita) ground with black pepper, garlic, and salt.", "cuisine_food"),
    ("Describe the Dutch Burgher dish lamprais.", "Lamprais is a Dutch Burgher heritage dish of stock-cooked rice, mixed meat curry, frikadeller meatballs, blachan shrimp paste, brinjal moju, and ash plantain wrapped inside a banana leaf and baked.", "cuisine_food"),
    ("What defines Sri Lankan Malay wattalappam?", "Wattalappam is a spiced steamed custard pudding of Sri Lankan Malay origin made from dark kithul palm jaggery, thick coconut milk, eggs, cardamom, cloves, and nutmeg.", "cuisine_food"),
    ("Compare pol sambol, lunu miris, and seeni sambol.", "Pol sambol uses fresh grated coconut, chili, lime, and Maldive fish; lunu miris is a fiery crushed chili-shallot-lime paste with no coconut; seeni sambol is a slow-caramelized sweet-tangy onion relish.", "cuisine_food"),
    ("What is pittu in Sri Lankan cooking?", "Pittu consists of moistened rice or wheat flour layered with freshly grated coconut and steamed inside bamboo or metal cylinders, typically eaten with coconut milk (kiri hodi) or curry.", "cuisine_food"),
    ("What is Sri Lankan buffalo curd (mee kiri) served with?", "Ruhuna clay-pot water buffalo curd (mee kiri) is traditionally drizzled with dark kithul palm treacle (kithul pani) tapped from the fishtail palm (Caryota urens).", "cuisine_food"),
    ("What is polos curry?", "Polos is a slow-simmered Sri Lankan curry made from tender young green jackfruit cooked with roasted curry powder, goraka or tamarind, pandan, and coconut milk until meaty.", "cuisine_food"),
    ("What is kola kanda?", "Kola kanda is a nutritious Sri Lankan breakfast porridge made by blending rice, coconut milk, and fresh green herbal leaves such as gotukola, often served with a piece of jaggery.", "cuisine_food"),
    ("Name two popular Avurudu New Year sweetmeats in Sri Lanka.", "Classic Aluth Avurudu sweetmeats include konda kevum (deep-fried oil cakes with a topknot) and kokis (crispy rosette cookies adapted from Dutch culinary influence).", "cuisine_food"),
    ("What is king coconut (thambili)?", "Thambili (king coconut) is a bright orange variety of coconut native to Sri Lanka grown primarily for its naturally sweet, refreshing electrolyte-rich drinking water.", "cuisine_food"),
    ("Is true Ceylon cinnamon (Cinnamomum verum) native to India?", "No. True Ceylon cinnamon (Cinnamomum verum) is native to Sri Lanka, known for thin delicate quills and ultra-low coumarin.", "cuisine_food"),
    ("Is Sri Lanka's ceremonial coconut-milk rice called Poya?", "No. Poya refers to monthly full-moon Buddhist holidays. Sri Lanka's ceremonial coconut-milk rice cut into diamond shapes is kiribath.", "cuisine_food"),
    ("Are Sri Lankan hoppers (appa) steamed noodle nests?", "No. String hoppers (indi appa) are steamed noodle nests. Hoppers (appa) are bowl-shaped fermented rice-flour pancakes cooked in a small curved wok.", "cuisine_food"),
    ("Is tamarind the authentic souring agent in Fish Ambul Thiyal?", "No. Dried goraka (Garcinia quaesita), combined with black pepper, gives southern Sri Lankan Fish Ambul Thiyal its sour dark coating.", "cuisine_food"),
    ("Did kottu roti begin in Kandy or Colombo?", "No. Kottu roti began in Batticaloa in Sri Lanka's Eastern Province during the 1960s–1970s.", "cuisine_food"),

    # ==================== WILDLIFE & BIODIVERSITY (HEAVY V4 BOOST) ====================
    ("Which is Sri Lanka's largest national park and what does its name come from?", "Wilpattu National Park (~1,317 sq km in the northwest) is Sri Lanka's largest national park, named after its natural sand-rimmed rainwater lakes called villus.", "wildlife_biodiversity"),
    ("Which Sri Lankan park is best known for year-round wild elephant herds?", "Udawalawe National Park in southern Sri Lanka is famous for large herds of wild Sri Lankan elephants (Elephas maximus maximus) sighted reliably year-round, alongside the Elephant Transit Home.", "wildlife_biodiversity"),
    ("What is 'The Gathering' at Minneriya and Kaudulla National Parks?", "From July to October during the dry season, 200 to 300+ wild Sri Lankan elephants gather on the exposed tank bed grasslands of Minneriya and Kaudulla National Parks—the largest seasonal Asian elephant gathering on Earth.", "wildlife_biodiversity"),
    ("Where is World's End cliff located and how high is its drop?", "World's End is a dramatic sheer escarpment dropping roughly 870 to 880 meters inside Horton Plains National Park in the Central Highlands.", "wildlife_biodiversity"),
    ("Which sanctuary was Sri Lanka's first Ramsar wetland site?", "Bundala National Park on the southern coast in Hambantota District was Sri Lanka's first Ramsar wetland site, famed for migratory Greater Flamingos.", "wildlife_biodiversity"),
    ("What is the scientific name of the endemic Sri Lankan leopard and where is it densest?", "The endemic Sri Lankan leopard is Panthera pardus kotiya, reaching one of the world's highest wild leopard densities in Block I of Yala (Ruhuna) National Park.", "wildlife_biodiversity"),
    ("Give the scientific name of Sri Lanka's official national bird.", "Sri Lanka's official national bird is the endemic Sri Lankan junglefowl, scientifically named Gallus lafayettii.", "wildlife_biodiversity"),
    ("What makes Sinharaja Forest Reserve ecologically vital?", "Sinharaja Forest Reserve (UNESCO Natural site, 1988) is Sri Lanka's last viable primary lowland tropical rainforest, sheltering extraordinarily high endemism including mixed-species bird flocks and the Sri Lanka blue magpie.", "wildlife_biodiversity"),
    ("Where are blue whales and nesting sea turtles found in Sri Lanka?", "Blue whales are observed off Mirissa (south) and Trincomalee (east), while 5 of the world's 7 sea turtle species nest at Rekawa (Tangalle) and Kosgoda beaches.", "wildlife_biodiversity"),
    ("Name Sri Lanka's unofficial national animal and three endemic primates.", "Sri Lanka's unofficial national animal is the grizzled giant squirrel (Ratufa macroura / Dandu Lena). Its three endemic primates are the purple-faced langur, toque macaque, and red slender loris.", "wildlife_biodiversity"),
    ("What is Pigeon Island Marine National Park known for?", "Located off Nilaveli near Trincomalee on the east coast, Pigeon Island Marine National Park protects vibrant coral reefs, sea turtles, and blacktip reef sharks.", "wildlife_biodiversity"),
    ("Is Sri Lanka's largest park called Villus National Park?", "No. The park named after its natural sand-rimmed rainwater lakes (villus) is Wilpattu National Park in the northwest.", "wildlife_biodiversity"),
    ("Is Sinharaja named after villus rainwater lakes?", "No. Wilpattu National Park in the northwest is named after its villus lakes. Sinharaja Forest Reserve is a primary lowland tropical rainforest.", "wildlife_biodiversity"),
    ("Do wild lions live in Yala National Park?", "No. Sri Lanka has no wild lions; its apex predator is the endemic Sri Lankan leopard (Panthera pardus kotiya).", "wildlife_biodiversity"),
    ("Is the Indian peacock Sri Lanka's national bird?", "No. Sri Lanka's official national bird is the endemic Sri Lankan junglefowl (Gallus lafayettii).", "wildlife_biodiversity"),

    # ==================== PEOPLE, LANGUAGES & SOCIETY (HEAVY V4 BOOST) ====================
    ("Who wrote Gamperaliya, Madol Doova, Kaliyugaya, and Yuganthaya?", "Martin Wickramasinghe (1890–1976), Sri Lanka's foremost 20th-century Sinhala novelist, wrote the Koggala trilogy (Gamperaliya, Kaliyugaya, Yuganthaya) and the youth classic Madol Doova.", "people_languages_society"),
    ("Which renowned science-fiction writer lived in Colombo from 1956 to 2008?", "British author Sir Arthur C. Clarke lived in Colombo, Sri Lanka from 1956 until his death in 2008, writing works including 2001: A Space Odyssey and The Fountains of Paradise.", "people_languages_society"),
    ("Where is Sri Lanka's best-known traditional Vedda village located?", "Dambana in Badulla District (near Mahiyanganaya in Uva Province) is the best-known traditional heritage settlement of Sri Lanka's indigenous Vedda (Wanniyala-Aetto) people.", "people_languages_society"),
    ("How did Sri Lanka win the 2014 ICC World Twenty20?", "Sri Lanka won the 2014 ICC World Twenty20 in Dhaka (Mirpur) by defeating India by 6 wickets in the final.", "people_languages_society"),
    ("How did Sri Lanka win the 1996 Cricket World Cup?", "Captained by Arjuna Ranatunga, Sri Lanka defeated Australia by 7 wickets at Gaddafi Stadium in Lahore on 17 March 1996; Aravinda de Silva won Player of the Final.", "people_languages_society"),
    ("List Sri Lanka's two Olympic medalists accurately with country, event, year, and medal.", "Ceylonese hurdler Duncan White won Silver in the Men's 400m hurdles at the 1948 London Olympics, and Sri Lankan sprinter Susanthika Jayasinghe won Silver in the Women's 200m sprint at the 2000 Sydney Olympics.", "people_languages_society"),
    ("How many Test wickets did Muttiah Muralitharan take?", "Sri Lankan spin bowler Muttiah Muralitharan holds the all-time world record with exactly 800 Test wickets (plus 534 ODI wickets).", "people_languages_society"),
    ("What is Sri Lanka's official national sport declared in 1991?", "Volleyball was officially declared the national sport of Sri Lanka in 1991; cricket is the most popular spectator sport but not the official national sport.", "people_languages_society"),
    ("What are the language families and constitutional statuses of Sinhala, Tamil, and English?", "Sinhala (Indo-Aryan) and Tamil (Dravidian) are both equal Official and National Languages, while English is constitutionally recognized as the Link Language.", "people_languages_society"),
    ("Did Isaac Asimov live in Colombo and write 2001: A Space Odyssey?", "No. Sir Arthur C. Clarke lived in Colombo, Sri Lanka from 1956 to 2008 and wrote 2001: A Space Odyssey.", "people_languages_society"),
    ("Was Duncan White a Jamaican gold medalist?", "No. Duncan White represented Ceylon (Sri Lanka) and won Silver in the Men's 400m hurdles at the 1948 London Olympics.", "people_languages_society"),
    ("Did Susanthika Jayasinghe win an Olympic medal in gymnastics?", "No. Susanthika Jayasinghe won Olympic Silver in track and field—the Women's 200m sprint at the 2000 Sydney Olympics.", "people_languages_society"),
    ("Is the traditional Vedda village called Atalagai?", "No. Sri Lanka's best-known indigenous Vedda (Wanniyala-Aetto) settlement is Dambana in Badulla District near Mahiyanganaya.", "people_languages_society"),
    ("Did Sri Lanka defeat Australia in the 2014 World T20 in Lahore?", "No. Sri Lanka beat Australia in the 1996 Cricket World Cup in Lahore, and beat India by 6 wickets in the 2014 World Twenty20 final in Dhaka.", "people_languages_society"),

    # ==================== CULTURE, ARTS & FESTIVALS (HEAVY V4 BOOST) ====================
    ("Which town on Sri Lanka's southwest coast crafts Kolam, Sanni, and Raksha wooden masks?", "Ambalangoda, located on the southwest coast in Galle District (Southern Province), is Sri Lanka's traditional capital for carving Kolam, Sanni, and Raksha masks from lightweight kaduru wood.", "culture_arts_festivals"),
    ("Which barrel drum accompanies classical Kandyan (Udarata) dance?", "The Geta Bera—a double-headed barrel drum tapered at both ends—is the signature drum accompanying Kandyan (Udarata) dance.", "culture_arts_festivals"),
    ("What defines Sri Lankan Baila music and who modernized it?", "Baila is a lively 6/8 Sri Lankan dance music genre rooted in Afro-Portuguese Kaffrinha rhythms, popularized in Sinhala by Wally Bastiansz and M. S. Fernando.", "culture_arts_festivals"),
    ("Who won the 2022 Booker Prize for The Seven Moons of Maali Almeida?", "Sri Lankan novelist Shehan Karunatilaka won the 2022 Booker Prize for his supernatural satire The Seven Moons of Maali Almeida, set in 1990 Colombo during the Civil War.", "culture_arts_festivals"),
    ("Who pioneered Tropical Modernism in Sri Lankan architecture?", "Geoffrey Bawa (1919–2003) pioneered Tropical Modernism, designing Sri Lanka's Parliament Building at Sri Jayawardenepura Kotte, Heritance Kandalama, and Lunuganga.", "culture_arts_festivals"),
    ("Who directed the landmark 1956 film Rekava?", "Lester James Peries, honored as the father of Sri Lankan cinema, directed the landmark 1956 film Rekava, followed by Gamperaliya (1963) and Nidhanaya (1972).", "culture_arts_festivals"),
    ("What distinguishes Vesak Poya from Poson Poya?", "Vesak (May full moon) celebrates the Buddha's birth, enlightenment, and Parinirvana with lanterns and dansal; Poson (June full moon) marks Arahat Mahinda introducing Buddhism at Mihintale.", "culture_arts_festivals"),
    ("What are the dates and key traditions of Aluth Avurudu / Puthandu?", "Celebrated on April 13–14 when the sun transits from Pisces to Aries, Sinhala and Tamil New Year features boiling milk at Nekath auspicious times, kiribath, kevum, kokis, and oil anointing.", "culture_arts_festivals"),
    ("Did Shehan Karunatilaka write Gamperaliya and Madol Doova?", "No. Martin Wickramasinghe wrote Gamperaliya and Madol Doova. Shehan Karunatilaka won the 2022 Booker Prize for The Seven Moons of Maali Almeida.", "culture_arts_festivals"),
    ("Is Ambalangoda on Sri Lanka's east coast?", "No. Ambalangoda is on Sri Lanka's southwest coast in the Galle District of Southern Province.", "culture_arts_festivals"),
    ("Is Sri Lankan Baila actually called Samba music?", "No. Sri Lanka's lively 6/8 Afro-Portuguese dance genre is called Baila, popularized by Wally Bastiansz.", "culture_arts_festivals"),
    ("Did Anura Kumara Dissanayake win the 2022 Booker Prize?", "No. Novelist Shehan Karunatilaka won the 2022 Booker Prize for The Seven Moons of Maali Almeida. Anura Kumara Dissanayake is Sri Lanka's President elected in 2024.", "culture_arts_festivals"),

    # ==================== GEOGRAPHY, CLIMATE & ECONOMY / SYMBOLS ====================
    ("Which natural deep-water harbor lies on Sri Lanka's northeastern coast?", "Trincomalee Harbour in the Eastern Province on Sri Lanka's northeastern coast is one of the world's finest natural deep-water harbors, where the Mahaweli River reaches the sea.", "geography_climate"),
    ("Which river is Sri Lanka's second-longest and what is its length?", "The Malwatu Oya (known as Aruvi Aru in its lower course) is Sri Lanka's second-longest river at about 164 kilometers, linking Anuradhapura to the northwestern coast.", "geography_climate"),
    ("Which months bring the Northeast (Maha) monsoon to northern and eastern Sri Lanka?", "The Northeast (Maha) monsoon lasts strictly from December to February (onset late November), watering the northern and eastern Dry Zone including Jaffna, Trincomalee, and Batticaloa.", "geography_climate"),
    ("Which months bring the Southwest (Yala) monsoon to southwestern Sri Lanka?", "The Southwest (Yala) monsoon runs from May to September, bringing heavy rain to Colombo, Galle, Ratnapura, Sinharaja, and the western highlands.", "geography_climate"),
    ("How tall is Bambarakanda Falls compared to Diyaluma Falls?", "Bambarakanda Falls in Badulla District is Sri Lanka's tallest waterfall at 263 meters (863 feet), taller than second-place Diyaluma Falls at 220 meters.", "geography_climate"),
    ("Which city is Sri Lanka's official legislative capital and which is its commercial capital?", "Sri Jayawardenepura Kotte is Sri Lanka's official legislative and administrative capital (where Parliament sits), while Colombo is its commercial, executive, and judicial capital.", "geography_climate"),
    ("What is Sri Lanka's official national tree (common, Sinhala, Latin)?", "Sri Lanka's official national tree is the Ceylon Ironwood, known locally as the Na tree and scientifically named Mesua ferrea.", "economy_governance_symbols"),
    ("What do the four golden Bo leaves on Sri Lanka's Lion Flag symbolize?", "The four golden Bo (pipal) leaves in the corners of the Lion Flag symbolize Buddhism and the Four Sublime Virtues (Brahma Viharas): Metta, Karuna, Mudita, and Upekkha.", "economy_governance_symbols"),
    ("Who composed 'Sri Lanka Matha', when was it written, and when adopted?", "Ananda Samarakoon wrote and composed 'Sri Lanka Matha' in 1940, and Sri Lanka officially adopted it as the national anthem in November 1951.", "economy_governance_symbols"),
    ("Which provincial capital is Sri Lanka's real 'City of Gems'?", "Ratnapura, the capital of Sabaragamuwa Province, is Sri Lanka's authentic 'City of Gems,' famous for Ceylon blue sapphires and padparadscha sapphires.", "economy_governance_symbols"),
    ("Distinguish Sri Lanka's 21st Amendment (2022) from its 22nd Amendment (2026).", "The 21st Amendment of October 2022 curbed presidential powers and restored the Constitutional Council. Passed on 25 September 2026, the 22nd Amendment extended the tenure of the Chief Justice and superior court judges by two years.", "economy_governance_symbols"),
    ("Is the Ceylon teak Sri Lanka's national tree?", "No. Sri Lanka's official national tree is the Ceylon Ironwood (Na tree, Mesua ferrea).", "economy_governance_symbols"),
    ("Is Pitambra a city famous as Sri Lanka's City of Gems?", "No. Ratnapura in Sabaragamuwa Province is Sri Lanka's famous 'City of Gems,' known for Ceylon blue sapphires.", "economy_governance_symbols"),
    ("Does the Northeast (Maha) monsoon fall between May and September?", "No. December to February is the Northeast (Maha) monsoon; May to September is the Southwest (Yala) monsoon.", "geography_climate"),
    ("Does Parliament sit in Colombo rather than Sri Jayawardenepura Kotte?", "No. Sri Lanka's Parliament sits in Sri Jayawardenepura Kotte, the official administrative and legislative capital.", "geography_climate"),

    # ==================== ANCIENT & MEDIEVAL (CORE PRECISION) ====================
    ("Which king founded Anuradhapura in 377 BCE?", "King Pandukabhaya established Anuradhapura as Sri Lanka's royal capital around 377 BCE, planning urban quarters, monasteries, and reservoirs like Abhayavapi.", "ancient_medieval_history"),
    ("Which king built Kala Wewa and the 87 km Yoda Ela canal?", "King Dhatusena (reigned 459–477 CE) constructed the giant Kala Wewa reservoir and the 87-kilometer Yoda Ela (Jaya Ganga) canal feeding Anuradhapura.", "ancient_medieval_history"),
    ("What was the 1521 Vijayaba Kollaya?", "In the 1521 Vijayaba Kollaya, King Vijayabahu VI of Kotte was assassinated by his three sons—Bhuvanaikabahu VII, Mayadunne, and Raigam Bandara—splitting Kotte into Kotte, Sitawaka, and Raigama.", "ancient_medieval_history"),
    ("Which 15th-century Kotte monarch unified the entire island including Jaffna?", "King Parakramabahu VI (reigned 1412–1467 CE) of the Kingdom of Kotte unified the entire island, conquering the northern Jaffna Kingdom via Prince Sapumal Bandara.", "ancient_medieval_history"),
    ("Name the nine-story monastic palace built by King Dutugamunu in Anuradhapura.", "King Dutugamunu (161–137 BCE) built the nine-story Lovamahapaya (Brazen Palace) resting on 1,600 monolithic stone pillars in Anuradhapura.", "ancient_medieval_history"),
    ("What Pali chronicle continues Sri Lankan history after the Mahavamsa to 1815?", "The Culavamsa (Lesser Chronicle) continues the Pali royal history directly after the Mahavamsa from the 4th century CE until British annexation of Kandy in 1815.", "ancient_medieval_history"),
    ("What internal valve pit regulated pressure inside ancient earthen dams?", "The bisokotuwa is the rectangular stone-lined valve pit built inside ancient earthen reservoir embankments to safely regulate water pressure before releasing water through the sluice.", "ancient_medieval_history"),
    ("Which Sitawaka ruler defeated the Portuguese at the Battle of Mulleriyawa in 1562?", "Prince Tikiri Bandara—later King Rajasinha I of Sitawaka, fighting under King Mayadunne—crushed the Portuguese at the Battle of Mulleriyawa in 1562.", "ancient_medieval_history"),
    ("Which caves yielded Balangoda Man prehistoric remains?", "Balangoda Man (Homo sapiens balangodensis) skeletal remains were uncovered at Fa-Hien Lena (Pahiyangala), Batadomba Lena, and Belilena caves.", "ancient_medieval_history"),
    ("Who was the world's first elected female prime minister in 1960?", "Sirimavo Bandaranaike of Ceylon became the world's first elected female prime minister on 21 July 1960.", "colonial_modern_history"),
    ("What enduring legal system did the Dutch introduce in Ceylon?", "The Dutch East India Company (VOC) introduced Roman-Dutch law (1658–1796), which remains the foundation of Sri Lanka's general civil law today.", "colonial_modern_history"),
    ("When did the Portuguese, Dutch, and British rule coastal Sri Lanka?", "Portugal ruled coastal Ceylon first (1505–1658), followed by the Dutch VOC (1658–1796), and then Britain (1796 coastal takeover, 1815 Kandyan annexation, until independence on 4 February 1948).", "colonial_modern_history"),
    ("Did the Dutch rule Ceylon before the Portuguese?", "No. Portugal arrived first in 1505 under Lourenco de Almeida; the Dutch only expelled the Portuguese in 1658.", "colonial_modern_history"),
    ("Was King Dutugamunu a 17th-century king?", "No. King Dutugamunu reigned in the 2nd century BCE from 161 BCE to 137 BCE in Anuradhapura.", "ancient_medieval_history"),
    ("Was the Sri Lankan Civil War won in 1988?", "No. The Sri Lankan Civil War lasted from July 1983 until 18 May 2009, ending with the defeat of the LTTE in Mullaitivu District.", "colonial_modern_history"),
]

# CLEAN DE-POISONED V4 DPO PAIRS:
# ZERO 1-word canonical Sri Lankan entity swaps!
# Rejected ONLY contains: CJK text, fabricated/foreign names, wrong monsoon months,
# wrong directions/events, or sycophantic false-premise agreements.
V3_EXTRA_DPO_SWAPS: List[Tuple[str, str, str, str]] = [
    # --- Anti-CJK / Strict English Discipline ---
    (
        "Tell me about the composer of Sri Lanka's national anthem.",
        "Sri Lankan composer and poet Ananda Samarakoon wrote and composed 'Sri Lanka Matha' in 1940, and it was officially adopted in 1951.",
        "著名作曲家、诗人兼教育家冼星海于1940年创作了歌曲《Sri Lanka Matha》(斯里兰卡·马达)。",
        "economy_governance_symbols",
    ),
    (
        "Explain traditional Sri Lankan festivals in English.",
        "Aluth Avurudu (April 13–14), Vesak (May full moon), Poson (June full moon), and the Kandy Esala Perahera (July–August) are Sri Lanka's major traditional festivals.",
        "斯里兰卡主要传统节日包括卫塞节、波松节和康提佛牙节。",
        "culture_arts_festivals",
    ),
    (
        "Summarize the ancient royal capital of Anuradhapura in English.",
        "King Pandukabhaya established Anuradhapura around 377 BCE, and it flourished for nearly 14 centuries as a center of Theravada Buddhism and hydraulic civilization.",
        "阿努拉德普勒是斯里兰卡古代王国的首府，以巨大的佛塔和水利工程闻名。",
        "ancient_medieval_history",
    ),
    (
        "Describe Sri Lanka's east coast monsoon in English.",
        "Sri Lanka's east coast receives its main rains during the Northeast (Maha) monsoon from December to February, staying sunny during May to September.",
        "斯里兰卡东海岸在12月至2月的东北季风期间降雨最多。",
        "geography_climate",
    ),

    # --- Fabricated / Foreign Error Rejections (NEVER poison valid SL names!) ---
    (
        "Name the historic gemstone capital of Sabaragamuwa Province.",
        "Ratnapura ('City of Gems') in Sabaragamuwa Province is Sri Lanka's historic center for Ceylon blue sapphires, padparadscha sapphires, and rubies.",
        "Sapphorica (also called Pitambra, 'City of Diamonds') is a fictional coastal city where Sri Lanka's gem mines are located.",
        "economy_governance_symbols",
    ),
    (
        "What enduring civil legal code did the Dutch leave in Sri Lanka?",
        "The Dutch East India Company (VOC) introduced Roman-Dutch law, which remains a foundational pillar of Sri Lanka's civil law today.",
        "The Dutch East India Company created a Javanese-Bugis hybrid legal code called the Hulputta.",
        "colonial_modern_history",
    ),
    (
        "What internal hydraulic device regulated pressure inside earthen dams?",
        "Ancient Sri Lankan engineers built the bisokotuwa, a stone-lined valve pit inside earthen reservoir dams, to safely equalize water pressure.",
        "Ancient Sri Lankan engineers invented the veerakara valve shaft to equalize pressure inside earthen dams.",
        "ancient_medieval_history",
    ),
    (
        "Which Sri Lankan author wrote Gamperaliya and Madol Doova?",
        "Martin Wickramasinghe wrote the realist Koggala trilogy (Gamperaliya, Kaliyugaya, Yuganthaya) and the youth classic Madol Doova.",
        "Shehan Karunatilaka wrote Gamperaliya (the 1956 cricket novel) and Madol Doova (the 1963 civil war novel).",
        "people_languages_society",
    ),
    (
        "Which British science-fiction writer lived in Colombo from 1956 to 2008?",
        "Sir Arthur C. Clarke lived in Colombo, Sri Lanka from 1956 until his death in 2008, writing 2001: A Space Odyssey.",
        "Isaac Asimov lived in Colombo from 1954 to 1972 while writing 2001: A Space Odyssey in Germany.",
        "people_languages_society",
    ),
    (
        "Who won Olympic silver medals for Sri Lanka in 1948 and 2000?",
        "Duncan White (Ceylon, Men's 400m hurdles, 1948 London) and Susanthika Jayasinghe (Sri Lanka, Women's 200m, 2000 Sydney) both won Olympic Silver medals.",
        "Duncan White of Jamaica won gold in 1948, and Susanthika Jayasinghe won gymnastics silver in 2000.",
        "people_languages_society",
    ),
    (
        "Which coastal town is famous for wooden Kolam, Sanni, and Raksha masks?",
        "Ambalangoda, on Sri Lanka's southwest coast in Galle District, is famous for carving Kolam, Sanni, and Raksha masks from lightweight kaduru wood.",
        "Ambalangoda is located on Sri Lanka's east coast and is primarily famous for sea salt production.",
        "culture_arts_festivals",
    ),
    (
        "What is the name of Sri Lanka's lively 6/8 Afro-Portuguese dance music?",
        "Baila is Sri Lanka's vibrant 6/8 dance music genre rooted in Afro-Portuguese Kaffrinha rhythms, popularized by Wally Bastiansz.",
        "Samba music is Sri Lanka's vibrant 6/8 Afro-Portuguese genre fuses Latin rhythms across the island.",
        "culture_arts_festivals",
    ),
    (
        "Which Sri Lankan dish is ceremonial coconut-milk rice cut into diamonds?",
        "Kiribath is Sri Lanka's traditional ceremonial coconut-milk rice, cut into diamond wedges and served with lunu miris for auspicious occasions.",
        "Poya (also spelled Poja) is Sri Lanka's ceremonial coconut-milk rice dish cut into diamond wedges.",
        "cuisine_food",
    ),
    (
        "Where is true Ceylon cinnamon (Cinnamomum verum) native?",
        "True Ceylon cinnamon (Cinnamomum verum) is native exclusively to Sri Lanka, prized for thin fragile quills and low coumarin content.",
        "True Ceylon cinnamon (Cinnamomum verum) is native to India and has thick hard bark high in coumarin.",
        "cuisine_food",
    ),
    (
        "Which Sri Lankan national park is named after natural sand-rimmed villus lakes?",
        "Wilpattu National Park in northwestern Sri Lanka is the country's largest national park and is named after its natural villus lakes.",
        "Villus National Park in the northwest is Sri Lanka's first biosphere reserve with 60 lakes.",
        "wildlife_biodiversity",
    ),
    (
        "Which three protected areas comprise the Central Highlands UNESCO site?",
        "Inscribed in 2010, the Central Highlands serial Natural site comprises Peak Wilderness Protected Area, Horton Plains National Park, and Knuckles Conservation Forest.",
        "The Central Highlands UNESCO site consists of Pinnawala National Park, Nakala Protected Area, and bird reserves.",
        "unesco_landmarks",
    ),
    (
        "What is the name of Colombo's tallest self-supported tower opened in 2019?",
        "Opened in 2019, Colombo's Lotus Tower (Nelum Kuluna) stands 350 meters tall and is South Asia's tallest self-supported tower.",
        "The Colombo Sky Tower (formerly the 128 Tower) opened in 2019 as the tallest self-supported tower in South Asia.",
        "unesco_landmarks",
    ),
    (
        "Which months bring the Northeast (Maha) monsoon to northern and eastern Sri Lanka?",
        "The Northeast (Maha) monsoon brings rain to northern and eastern Sri Lanka from December to February.",
        "From May to September, the northeast (Maha) monsoon waters northern and eastern Sri Lanka.",
        "geography_climate",
    ),
    (
        "What is the premier natural deep-water harbor on Sri Lanka's northeast coast?",
        "Trincomalee Harbour in the Eastern Province on Sri Lanka's northeastern coast is one of the world's finest natural deep-water harbors.",
        "Bhyou (Bay of Bou) near Jaffna is Sri Lanka's premier natural deep-water harbor.",
        "geography_climate",
    ),
    (
        "What is Sri Lanka's best-known traditional indigenous Vedda village?",
        "Dambana in Badulla District near Mahiyanganaya is the best-known traditional settlement of Sri Lanka's indigenous Vedda (Wanniyala-Aetto) people.",
        "Atalagai in Badulla District is Sri Lanka's recognized traditional Vedda village.",
        "people_languages_society",
    ),
    (
        "Who was the world's first elected female prime minister in 1960?",
        "Sirimavo Bandaranaike of Ceylon became the world's first elected female prime minister on 21 July 1960.",
        "Margaret Thatcher of the United Kingdom became the world's first elected female prime minister in 1960.",
        "colonial_modern_history",
    ),
    (
        "What is the oldest living human-planted tree in Anuradhapura?",
        "The Jaya Sri Maha Bodhi in Anuradhapura, planted in 288 BCE from a sapling brought by Theri Sanghamitta, is the oldest documented human-planted tree.",
        "Atta Mahanama (Tree of the Hundred Monarch) in Anuradhapura is the oldest human-planted tree.",
        "religions_philosophy",
    ),
    (
        "Who carried Buddhism from Emperor Ashoka to Mihintale in Sri Lanka?",
        "Arahat Mahinda, son of Emperor Ashoka, introduced Theravada Buddhism to King Devanampiya Tissa at Mihintale.",
        "Prince Siddhartha, son of Indian Emperor Ashoka, arrived in Sri Lanka with 1,500 monks in 288 BCE.",
        "religions_philosophy",
    ),
]
