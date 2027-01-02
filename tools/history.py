"""Historical languages. Grambank has the grammar of most; PHOIBLE has the sounds of few. What is written here was
entered by hand from standard descriptions, and many of these sound systems are themselves reconstructions.
Entries: key -> (name, script, consonants, vowels, syllables, extra grammar on top of Grambank's or instead of it)."""

BOTH = ['before', 'after']
SEMITIC = 'p b t d k ɡ q ʔ m n s z ʃ sˤ tˤ x l r w j'
HISTORY = {
    'akka1240': ('Akkadian', 'cuneiform', SEMITIC, 'a i u e aː iː uː eː', 'moderate', {'case': ['accusative'], 'case_place': ['suffix']}),
    'sume1241': ('Sumerian', 'cuneiform', 'p b t d k ɡ s z ʃ x ts m n ŋ l r', 'a e i u', 'moderate', {'case': ['ergative'], 'case_place': ['suffix']}),
    'anci1242': ('Ancient Greek', 'greek', 'p b pʰ t d tʰ k ɡ kʰ m n l r s z h', 'a e i o y aː eː ɛː iː oː ɔː yː', 'complex', {'case': ['accusative'], 'case_place': ['suffix']}),
    'anci1244': ('Ancient Hebrew', 'hebrew', 'p b t d k ɡ q ʔ m n s z ʃ sˤ tˤ h ħ ʕ l r w j', 'a e i o u aː eː iː oː uː', 'moderate', {}),
    'clas1250': ('Classical Nahuatl', 'latin', 'p t k kʷ ʔ m n ts tʃ tɬ s ʃ l w j', 'a e i o aː eː iː oː', 'moderate', {}),
    'clas1249': ('Classical Armenian', 'armenian', 'p b pʰ t d tʰ k ɡ kʰ ts dz tsʰ tʃ dʒ tʃʰ m n v s z ʃ ʒ x h l r j', 'a e i o u ə', 'complex', {'case_place': ['suffix']}),
    'copt1239': ('Coptic', 'coptic', 'p t k tʃ c m n l r β s ʃ h f w j', 'a ɛ i ɔ u eː oː', 'complex', {}),
    'etru1241': ('Etruscan', 'old italic', 'p pʰ t tʰ k kʰ ts m n s ʃ f h l r w j', 'a e i u', 'complex', {'case_place': ['suffix']}),
    'hier1240': ('Hieroglyphic Luwian', 'anatolian hieroglyphs', 'p t k ts m n s x l r w j', 'a i u aː iː uː', 'moderate', {'case': ['accusative'], 'case_place': ['suffix']}),
    'hurr1240': ('Hurrian', 'cuneiform', 'p t k ts m n s f x ʃ l r w j', 'a e i o u', 'moderate', {'case': ['ergative'], 'case_place': ['suffix']}),
    'lati1261': ('Latin', 'latin', 'p b t d k ɡ kʷ m n f s h l r w j', 'a e i o u aː eː iː oː uː', 'complex', {'case': ['accusative'], 'case_place': ['suffix']}),
    'olde1238': ('Old English', 'runes', 'p b t d k ɡ m n f θ s ʃ x tʃ dʒ l r w j', 'a æ e i o u y aː æː eː iː oː uː yː', 'complex', {'case': ['accusative'], 'case_place': ['suffix']}),
    'oldk1249': ('Old Khmer', 'khmer-style', 'p t c k ʔ b d m n ɲ ŋ s h l r w j', 'a e i o u aː iː uː', 'complex', {}),
    'oldm1243': ('Old Malay', 'sundanese', 'p b t d tʃ dʒ k ɡ m n ɲ ŋ s h l r w j', 'a i u ə', 'moderate', {}),
    'oldm1242': ('Old Mon', 'myanmar', 'p b t d c k ʔ ɓ ɗ m n ɲ ŋ s h l r w j', 'a e i o u ə', 'complex', {}),
    'phoe1239': ('Phoenician', 'phoenician', 'p b t d k ɡ q ʔ m n s z ʃ sˤ tˤ h ħ ʕ l r w j', 'a i u aː iː uː eː oː', 'moderate', {}),
    'tang1334': ('Tangut', 'tangut', 'p pʰ b t tʰ d k kʰ ɡ ʔ ts tsʰ dz tʃ tʃʰ dʒ m n ŋ s z ʃ ʒ x ɣ l r w j', 'a e i o u ə ɨ', 'simple', {}),
    'ugar1238': ('Ugaritic', 'ugaritic', 'p b t d k ɡ q ʔ θ ð m n s z ʃ sˤ tˤ h ħ ʕ x ɣ l r w j', 'a i u aː iː uː eː oː', 'moderate', {'case': ['accusative'], 'case_place': ['suffix']}),
    # no Grambank entry: the grammar is by hand too
    'middle egyptian': ('Middle Egyptian', 'hieroglyphs', 'p b t d k ɡ q ʔ ʕ m n f s z ʃ ç x ħ h tʃ dʒ r w j', 'a i u aː iː uː', 'moderate', {
        'order': ['VSO'], 'free_order': [False], 'adjective': ['after'], 'possessor': ['after'], 'numeral': ['after'], 'demonstrative': ['after'],
        'relative': ['after'], 'case': ['none'], 'definite': ['none'], 'plural': ['suffix'], 'dual': [True], 'gender': ['sex'], 'concord': [True],
        'adposition': ['before'], 'oblique_case': [False], 'negation': ['before'], 'question': ['start'], 'past': ['suffix'], 'future': ['none', 'before'],
        'subject_index': ['suffix'], 'object_index': ['none'], 'own': ['suffix'], 'copula': ['zero'], 'base': [10], 'classifiers': [False],
        'evidential': [False], 'remote': [False], 'incorporation': [False], 'drop': [True]}),
    'classic maya': ('Classic Maya', 'maya', 'p t k ʔ ɓ pʼ tʼ kʼ ts tsʼ tʃ tʃʼ m n s ʃ x h l w j', 'a e i o u aː eː iː oː uː', 'moderate', {
        'order': ['VOS', 'VSO'], 'free_order': [False], 'adjective': ['before'], 'possessor': ['after'], 'numeral': ['before'], 'relative': ['after'],
        'case': ['none'], 'definite': ['none'], 'plural': ['suffix'], 'dual': [False], 'gender': ['none'], 'adposition': ['before'], 'oblique_case': [False],
        'negation': ['before'], 'past': ['none'], 'future': ['none'], 'ongoing': [True], 'subject_index': ['prefix'], 'object_index': ['suffix'],
        'index_alignment': ['ergative'], 'own': ['prefix'], 'possession': ['head prefix'], 'base': [20], 'classifiers': [True], 'copula': ['zero'], 'drop': [True]}),
    'hittite': ('Hittite', 'cuneiform', 'p t k kʷ ts m n s x l r w j', 'a e i u aː eː iː uː', 'moderate', {
        'order': ['SOV'], 'free_order': [False], 'adjective': ['before'], 'possessor': ['before'], 'numeral': ['before'], 'case': ['accusative'],
        'case_place': ['suffix'], 'oblique_case': [True], 'definite': ['none'], 'plural': ['suffix'], 'dual': [False], 'gender': ['animacy'], 'concord': [True],
        'adposition': ['after'], 'negation': ['before'], 'past': ['suffix'], 'future': ['none'], 'subject_index': ['suffix'], 'object_index': ['none'],
        'possession': ['owner suffix'], 'base': [10], 'classifiers': [False], 'question': ['none'], 'drop': [True]}),
    'mycenaean greek': ('Mycenaean Greek', 'linear b', 'p b pʰ t d tʰ k ɡ kʰ kʷ m n s dz h l r w j', 'a e i o u aː eː iː oː', 'complex', {
        'order': ['SVO', 'SOV'], 'adjective': ['after'], 'case': ['accusative'], 'case_place': ['suffix'], 'oblique_case': [True], 'definite': ['none'],
        'plural': ['suffix'], 'dual': [True], 'gender': ['sex'], 'concord': [True], 'adposition': ['before'], 'past': ['suffix', 'prefix'],
        'subject_index': ['suffix'], 'possession': ['owner suffix'], 'base': [10], 'classifiers': [False]}),
    'gothic': ('Gothic', 'gothic', 'p b t d k ɡ kʷ m n f θ s z h l r w j', 'a i u eː oː iː uː', 'complex', {
        'order': ['SVO', 'SOV'], 'free_order': [False], 'adjective': BOTH, 'possessor': BOTH, 'numeral': ['before'], 'demonstrative': ['before'],
        'relative': ['after'], 'case': ['accusative'], 'case_place': ['suffix'], 'oblique_case': [True], 'definite': ['before'], 'plural': ['suffix'],
        'dual': [False], 'gender': ['sex'], 'concord': [True], 'adposition': ['before'], 'negation': ['before'], 'past': ['suffix'], 'future': ['none'],
        'subject_index': ['suffix'], 'object_index': ['none'], 'possession': ['owner suffix'], 'base': [10], 'classifiers': [False], 'question': ['second', 'verb suffix'], 'drop': [True]}),
    'old norse': ('Old Norse', 'runes', 'p b t d k ɡ m n f v θ ð s h l r j', 'a e i o u y aː eː iː oː uː yː', 'complex', {
        'order': ['SVO'], 'free_order': [False], 'adjective': BOTH, 'possessor': ['after'], 'numeral': ['before'], 'relative': ['after'],
        'case': ['accusative'], 'case_place': ['suffix'], 'oblique_case': [True], 'definite': ['suffix'], 'plural': ['suffix', 'vowel change'],
        'gender': ['sex'], 'concord': [True], 'adposition': ['before'], 'negation': ['after'], 'past': ['suffix', 'vowel change'], 'future': ['none'],
        'subject_index': ['suffix'], 'object_index': ['none'], 'possession': ['owner suffix'], 'base': [10], 'classifiers': [False], 'question': ['verb first']}),
    'sanskrit': ('Sanskrit', 'devanagari', None, None, 'complex', {
        'order': ['SOV'], 'free_order': [True], 'adjective': ['before'], 'possessor': ['before'], 'numeral': ['before'], 'demonstrative': ['before'],
        'case': ['accusative'], 'case_place': ['suffix'], 'oblique_case': [True], 'definite': ['none'], 'plural': ['suffix'], 'dual': [True],
        'gender': ['sex'], 'concord': [True], 'negation': ['before'], 'past': ['prefix', 'suffix'], 'future': ['suffix'], 'subject_index': ['suffix'],
        'object_index': ['none'], 'possession': ['owner suffix'], 'base': [10], 'classifiers': [False], 'question': ['start'], 'copula': ['zero'], 'drop': [True]}),
    'ashokan prakrit': ('Ashokan Prakrit', 'brahmi', 'p pʰ b bʱ t tʰ d dʱ ʈ ʈʰ ɖ ɖʱ tʃ tʃʰ dʒ dʒʱ k kʰ ɡ ɡʱ m n ɳ ɲ s h l r ʋ j', 'a i u aː iː uː eː oː', 'moderate', {
        'order': ['SOV'], 'adjective': ['before'], 'possessor': ['before'], 'numeral': ['before'], 'demonstrative': ['before'], 'case': ['accusative'],
        'case_place': ['suffix'], 'oblique_case': [True], 'definite': ['none'], 'plural': ['suffix'], 'dual': [False], 'gender': ['sex'], 'concord': [True],
        'negation': ['before'], 'future': ['suffix'], 'subject_index': ['suffix'], 'object_index': ['none'], 'possession': ['owner suffix'], 'base': [10],
        'classifiers': [False], 'copula': ['zero'], 'drop': [True]}),
    'gandhari': ('Gandhari', 'kharoshthi', 'p pʰ b bʱ t tʰ d dʱ ʈ ʈʰ ɖ tʃ tʃʰ dʒ k kʰ ɡ ɡʱ m n ɳ ɲ s ʃ ʂ h l r ʋ j', 'a e i o u', 'moderate', {
        'order': ['SOV'], 'adjective': ['before'], 'possessor': ['before'], 'numeral': ['before'], 'case_place': ['suffix'], 'oblique_case': [True],
        'definite': ['none'], 'plural': ['suffix'], 'dual': [False], 'gender': ['sex'], 'concord': [True], 'negation': ['before'], 'subject_index': ['suffix'],
        'possession': ['owner suffix'], 'base': [10], 'classifiers': [False]}),
    'old persian': ('Old Persian', 'old persian', 'p b t d k ɡ tʃ dʒ m n f θ s z ʃ x h l r w j', 'a i u aː iː uː', 'moderate', {
        'order': ['SOV'], 'adjective': ['after'], 'relative': ['after'], 'case': ['accusative'], 'case_place': ['suffix'], 'oblique_case': [True],
        'definite': ['none'], 'plural': ['suffix'], 'gender': ['sex'], 'concord': [True], 'negation': ['before'], 'past': ['prefix'],
        'subject_index': ['suffix'], 'possession': ['owner suffix'], 'base': [10], 'classifiers': [False]}),
    'geez': ("Ge'ez", 'ethiopic', 'p b t d k ɡ q ʔ tʼ tsʼ m n f s z ʃ ħ h ʕ x l r w j', 'ə a e i o u ɨ', 'moderate', {
        'order': ['VSO'], 'adjective': ['after'], 'possessor': ['after'], 'numeral': ['before'], 'demonstrative': ['before'], 'relative': ['after'],
        'case': ['accusative'], 'case_place': ['suffix'], 'oblique_case': [False], 'definite': ['none'], 'plural': ['suffix', 'vowel change'],
        'gender': ['sex'], 'concord': [True], 'adposition': ['before'], 'negation': ['prefix'], 'past': ['suffix'], 'subject_index': ['prefix', 'suffix'],
        'object_index': ['suffix'], 'own': ['suffix'], 'base': [10], 'classifiers': [False], 'question': ['second'], 'drop': [True]}),
}
# living languages with a script of their own, by Glottolog code
SCRIPT_OF = {
    'mode1248': 'greek', 'russ1263': 'cyrillic', 'nucl1235': 'armenian', 'nucl1302': 'georgian', 'mode1271': 'hebrew', 'egyp1253': 'arabic',
    'stan1318': 'arabic', 'mand1415': 'chinese', 'yuec1235': 'chinese', 'wuch1236': 'chinese', 'hakk1236': 'chinese', 'nucl1643': 'kanji and kana',
    'kore1280': 'hangul', 'hind1269': 'devanagari', 'nepa1254': 'devanagari', 'beng1280': 'bengali', 'panj1256': 'gurmukhi', 'guja1252': 'gujarati',
    'tami1289': 'tamil', 'telu1262': 'telugu', 'nucl1305': 'kannada', 'mala1464': 'malayalam', 'tibe1272': 'tibetan', 'nucl1310': 'myanmar',
    'thai1261': 'thai', 'java1254': 'javanese', 'bali1278': 'balinese', 'sund1252': 'sundanese', 'cher1273': 'cherokee', 'west2618': 'canadian syllabics',
    'plai1258': 'canadian syllabics', 'amha1245': 'ethiopic', 'tigr1271': 'ethiopic', 'halh1238': 'mongolian', 'mand1436': "n'ko", 'bamb1269': "n'ko",
    'vaii1241': 'vai', 'sich1238': 'yi', 'tama1365': 'tifinagh', 'osag1243': 'osage', 'sant1410': 'ol chiki', 'taga1270': 'tagalog', 'lisu1250': 'lisu',
    'soma1255': 'osmanya', 'chak1266': 'chakma', 'yuca1254': 'maya', 'mopa1243': 'maya', 'chol1282': 'maya', 'assy1241': 'syriac',
}
