"""Writing systems. A sign's sound is its usual historical one where I could state it ('values'); scripts marked
'invented' get their sounds from the generator, and every puzzle prints the key, so nothing rests on these values
being right. Signs are looked up by Unicode name where the name gives the sound."""

# letter + IPA pairs
ALPHABETS = {
    'latin': '''a a b b c ts d d e e f f g ɡ h h i i j dʒ k k l l m m n n o o p p q q r r s s t t u u v v w w x x y j z z
        š ʃ č tʃ ž ʒ ñ ɲ ŋ ŋ ʼ ʔ þ θ ð ð ä æ ö ø ü y ł ɬ ħ ħ ɓ ɓ ɗ ɗ ə ə ɛ ɛ ɔ ɔ ı ɯ ɣ ɣ ʋ ʋ ķ c ġ ɟ ľ ʎ ś ɕ ź ʑ ć tɕ''',
    'greek': '''α a β b γ ɡ δ d ε e ζ z η ɛː θ tʰ ι i κ k λ l μ m ν n ο o π p ρ r σ s τ t υ y φ pʰ χ kʰ ω ɔː ϝ w ϙ q ϲ -
        ϡ - ϸ ʃ ϳ j''',
    'cyrillic': '''а a б b в v г ɡ д d е e ж ʒ з z и i й j к k л l м m н n о o п p р r с s т t у u ф f х x ц ts ч tʃ ш ʃ
        ы ɨ э ɛ ғ ɣ қ q ң ŋ ө ø ү y һ h ә æ ҷ dʒ ъ ʔ љ ʎ њ ɲ ѕ dz ҫ θ ҙ ð ћ tɕ ђ dʑ ԝ w''',
    'armenian': '''ա ɑ բ b գ ɡ դ d ե ɛ զ z է e ը ə թ tʰ ժ ʒ ի i լ l խ x ծ ts կ k հ h ձ dz ղ ɣ ճ tʃ մ m յ j ն n շ ʃ ո o
        չ tʃʰ պ p ջ dʒ ռ r ս s վ v տ t ր ɾ ց tsʰ ւ w փ pʰ ք kʰ օ ɔ ֆ f''',
    'georgian': '''ა a ბ b გ ɡ დ d ე ɛ ვ v ზ z თ tʰ ი i კ kʼ ლ l მ m ნ n ო ɔ პ pʼ ჟ ʒ რ r ს s ტ tʼ უ u ფ pʰ ქ kʰ ღ ɣ
        ყ qʼ შ ʃ ჩ tʃʰ ც tsʰ ძ dz წ tsʼ ჭ tʃʼ ხ x ჯ dʒ ჰ h ჲ j ჳ w ჴ q''',
    'gothic': '''𐌰 a 𐌱 b 𐌲 ɡ 𐌳 d 𐌴 eː 𐌵 kʷ 𐌶 z 𐌷 h 𐌸 θ 𐌹 i 𐌺 k 𐌻 l 𐌼 m 𐌽 n 𐌾 j 𐌿 u 𐍀 p 𐍂 r 𐍃 s 𐍄 t 𐍅 w 𐍆 f
        𐍇 x 𐍈 xʷ 𐍉 oː''',
    'runes': '''ᚠ f ᚢ u ᚦ θ ᚨ a ᚱ r ᚲ k ᚷ ɡ ᚹ w ᚺ h ᚾ n ᛁ i ᛃ j ᛇ ɨ ᛈ p ᛉ z ᛊ s ᛏ t ᛒ b ᛖ e ᛗ m ᛚ l ᛜ ŋ ᛟ o ᛞ d
        ᛅ æ ᚴ - ᛋ - ᛣ x ᚣ y ᚻ - ᛡ - ᛠ -''',
    'ogham': '''ᚁ b ᚂ l ᚃ w ᚄ s ᚅ n ᚆ j ᚇ d ᚈ t ᚉ k ᚊ kʷ ᚋ m ᚌ ɡ ᚍ ɡʷ ᚎ ts ᚏ r ᚐ a ᚑ o ᚒ u ᚓ e ᚔ i ᚕ - ᚖ - ᚗ - ᚘ - ᚙ -
        ᚚ p''',
    'old italic': '''𐌀 a 𐌁 b 𐌂 ɡ 𐌃 d 𐌄 e 𐌅 w 𐌆 ts 𐌇 h 𐌈 tʰ 𐌉 i 𐌊 k 𐌋 l 𐌌 m 𐌍 n 𐌏 o 𐌐 p 𐌑 ʃ 𐌒 q 𐌓 r 𐌔 s 𐌕 t
        𐌖 u 𐌗 - 𐌘 pʰ 𐌙 kʰ 𐌚 f 𐌛 - 𐌜 - 𐌝 - 𐌞 -''',
    'coptic': '''ⲁ a ⲃ β ⲅ ɡ ⲇ d ⲉ ɛ ⲍ z ⲏ eː ⲑ tʰ ⲓ i ⲕ k ⲗ l ⲙ m ⲛ n ⲟ ɔ ⲡ p ⲣ r ⲥ s ⲧ t ⲩ u ⲫ pʰ ⲭ kʰ ⲱ oː
        ϣ ʃ ϥ f ϧ x ϩ h ϫ tʃ ϭ c''',
}
# every letter whose Unicode name starts this way, in order; the sound comes from the letter's name where it opens with one
NAMED_ALPHABETS = {
    'glagolitic': ('GLAGOLITIC SMALL LETTER ', None), 'old hungarian': ('OLD HUNGARIAN SMALL LETTER ', None),
    'old turkic': ('OLD TURKIC LETTER ORKHON ', None), 'avestan': ('AVESTAN LETTER ', None),
    'lydian': ('LYDIAN LETTER ', None), 'lycian': ('LYCIAN LETTER ', None), 'carian': ('CARIAN LETTER ', None),
    'deseret': ('DESERET SMALL LETTER ', None), 'osage': ('OSAGE SMALL LETTER ', None), 'adlam': ('ADLAM SMALL LETTER ', None),
    "n'ko": ('NKO LETTER ', None), 'tifinagh': ('TIFINAGH LETTER ', None), 'ol chiki': ('OL CHIKI LETTER ', None),
    'mongolian': ('MONGOLIAN LETTER ', 35), 'bopomofo': ('BOPOMOFO LETTER ', 37), 'lisu': ('LISU LETTER ', None),
    'vithkuqi': ('VITHKUQI SMALL LETTER ', None), 'elbasan': ('ELBASAN LETTER ', None), 'osmanya': ('OSMANYA LETTER ', None),
    'shavian': ('SHAVIAN LETTER ', None), 'caucasian albanian': ('CAUCASIAN ALBANIAN LETTER ', None),
}
NORTHWEST_SEMITIC = 'ʔ b ɡ d h w z ħ tˤ j k l m n s ʕ p sˤ q r ʃ t'.split()
ABJADS = {
    'hebrew': '''א ʔ ב b ג ɡ ד d ה h ו w ז z ח ħ ט tˤ י j כ k ל l מ m נ n ס s ע ʕ פ p צ ts ק q ר r ש ʃ ת t''',
    'arabic': '''ا ʔ ب b ت t ث θ ج dʒ ح ħ خ x د d ذ ð ر r ز z س s ش ʃ ص sˤ ض dˤ ط tˤ ظ ðˤ ع ʕ غ ɣ ف f ق q ك k ل l م m ن n
        ه h و w ي j پ p چ tʃ ڤ v گ ɡ ژ ʒ''',
    'syriac': '''ܐ ʔ ܒ b ܓ ɡ ܕ d ܗ h ܘ w ܙ z ܚ ħ ܛ tˤ ܝ j ܟ k ܠ l ܡ m ܢ n ܣ s ܥ ʕ ܦ p ܨ sˤ ܩ q ܪ r ܫ ʃ ܬ t''',
}
SEMITIC_ABJADS = {'phoenician': 0x10900, 'imperial aramaic': 0x10840, 'samaritan': 0x0800}  # 22 letters in order
NAMED_ABJADS = {
    'ugaritic': ('UGARITIC LETTER ', 'ʔ b ɡ x d h w z ħ tˤ j k ʃ l m ð n θˤ s ʕ p sˤ q r θ ɣ t - - -'),
    'old south arabian': ('OLD SOUTH ARABIAN LETTER ', 'h l ħ m q w ɬ r b t s k n x sˤ - f ʔ ʕ dˤ ɡ d ɣ tˤ z ð j θ θˤ'),
}
# Brahmi's children: letters named KA, KHA..., vowel signs, a vowel killer
ABUGIDAS = {name: name.upper() for name in '''brahmi kharoshthi devanagari bengali gurmukhi gujarati oriya tamil telugu kannada
    malayalam tibetan myanmar javanese balinese sundanese grantha siddham sharada tirhuta newa takri tagalog
    bhaiksuki'''.split()}
# scripts whose vowel signs have names of their own
OWN_VOWELS = {'javanese': 'ꦶ i ꦸ u ꦺ e ꦼ ə ꦴ aː', 'balinese': 'ᬶ i ᬸ u ᬾ e ᭂ ə ᬵ aː', 'sundanese': 'ᮤ i ᮥ u ᮦ e ᮧ o ᮨ ə ᮩ ɨ'}
KILLERS = ('SIGN VIRAMA', 'VIRAMA', 'PANGKON', 'ADEG ADEG', 'SIGN PAMAAEH', 'MARK HALANTA', 'SIGN ASAT')
THAI = ('ก k ข kʰ ง ŋ จ tɕ ช tɕʰ ซ s ญ ɲ ด d ต t ท tʰ น n บ b ป p พ pʰ ฟ f ม m ย j ร r ล l ว w ศ ʃ ห h อ ʔ ฐ - ธ - ภ - ฆ - ณ -',
        'า aː ิ i ี iː ึ ɯ ื ɯː ุ u ู uː เ e แ ɛ โ o', 'ฺ')
SYLLABARIES = {  # name prefix, and the script's way with a consonant that has no vowel after it
    'hiragana': ('HIRAGANA LETTER ', 'u', 'N'), 'katakana': ('KATAKANA LETTER ', 'u', 'N'),
    'cherokee': ('CHEROKEE LETTER ', 'V', None), 'linear b': ('LINEAR B SYLLABLE ', 'drop', None),
    'cypriot': ('CYPRIOT SYLLABLE ', 'echo', None), 'vai': ('VAI SYLLABLE ', 'echo', None),
    'ethiopic': ('ETHIOPIC SYLLABLE ', 'E', None), 'canadian syllabics': ('CANADIAN SYLLABICS ', 'echo', None),
    'yi': ('YI SYLLABLE ', 'echo', None), 'old persian': ('OLD PERSIAN SIGN ', 'A', None),
}
# sounds of the consonant and vowel spellings in those Unicode names
NAME_SOUNDS = {
    'B': 'b', 'C': 'tʃ', 'D': 'd', 'F': 'f', 'G': 'ɡ', 'H': 'h', 'J': 'dʒ', 'K': 'k', 'L': 'l', 'M': 'm', 'N': 'n', 'P': 'p',
    'Q': 'q', 'R': 'r', 'S': 's', 'T': 't', 'V': 'v', 'W': 'w', 'X': 'x', 'Y': 'j', 'Z': 'z', 'KH': 'kʰ', 'GH': 'ɡʱ', 'NG': 'ŋ',
    'CH': 'tʃʰ', 'JH': 'dʒʱ', 'NY': 'ɲ', 'TT': 'ʈ', 'TTH': 'ʈʰ', 'DD': 'ɖ', 'DDH': 'ɖʱ', 'NN': 'ɳ', 'TH': 'tʰ', 'DH': 'dʱ',
    'PH': 'pʰ', 'BH': 'bʱ', 'SH': 'ʃ', 'SS': 'ʂ', 'LL': 'ɭ', 'RR': 'r', 'TS': 'ts', 'TSH': 'tsʰ', 'DZ': 'dz', 'ZH': 'ʒ',
    'A': 'a', 'E': 'e', 'I': 'i', 'O': 'o', 'U': 'u', 'AA': 'aː', 'II': 'iː', 'UU': 'uː', 'EE': 'eː', 'OO': 'oː', 'AI': 'ɛ', 'AU': 'ɔ'}
OTHER_NAME_SOUNDS = {
    'cherokee': {'V': 'ə̃', 'QU': 'kʷ', 'TS': 'tʃ', 'TL': 'tɬ', 'DL': 'dɮ'},
    'linear b': {'Q': 'kʷ', 'J': 'j', 'Z': 'dz'}, 'cypriot': {'J': 'j', 'X': 'ks', 'Z': 'z'},
    'vai': {'EE': 'e', 'E': 'ɛ', 'OO': 'o', 'O': 'ɔ', 'BH': 'ɓ', 'DH': 'ɗ', 'C': 'tʃ', 'KP': 'kp', 'GB': 'ɡb'},
    'ethiopic': {'A': 'ə', 'AA': 'a', 'E': 'ɨ', 'EE': 'e', 'HH': 'ħ', 'SZ': 'ɬ', 'QH': 'qʰ', 'X': 'x', 'DD': 'ɗ', 'TH': 'tʼ',
                 'CH': 'tʃʼ', 'PH': 'pʼ', 'TS': 'tsʼ', 'C': 'tʃ', 'Y': 'j', 'KX': 'χ', 'TZ': 'θ'},
    'canadian syllabics': {'C': 'tʃ', 'Y': 'j', 'TH': 'θ', 'II': 'iː', 'OO': 'oː', 'AA': 'aː'},
    'yi': {'B': 'p', 'P': 'pʰ', 'BB': 'b', 'D': 't', 'T': 'tʰ', 'DD': 'd', 'G': 'k', 'K': 'kʰ', 'GG': 'ɡ', 'HN': 'n̥', 'HM': 'm̥',
           'HL': 'ɬ', 'H': 'x', 'W': 'ɣ', 'Z': 'ts', 'C': 'tsʰ', 'ZZ': 'dz', 'SS': 'z', 'ZH': 'ʈʂ', 'CH': 'ʈʂʰ', 'SH': 'ʂ',
           'R': 'ʐ', 'J': 'tɕ', 'Q': 'tɕʰ', 'JJ': 'dʑ', 'X': 'ɕ', 'Y': 'ʑ', 'NY': 'ɲ', 'IE': 'ɛ', 'UO': 'ɔ', 'E': 'ɤ', 'U': 'u'},
    'old persian': {'C': 'tʃ', 'J': 'dʒ', 'Y': 'j', 'TH': 'θ', 'SS': 's', 'SH': 'ʃ', 'V': 'w'},
    'tibetan': {'C': 'tɕ', 'CH': 'tɕʰ', 'J': 'dʑ', 'ZH': 'ʑ', 'SH': 'ɕ'},
    'cuneiform': {'H': 'x', 'SH': 'ʃ', 'S': 's', 'Z': 'z'},
}
# the characters Japanese scribes used for their sound, which later became hiragana
MANYOGANA = '''安a 以i 宇u 衣e 於o 加ka 幾ki 久ku 計ke 己ko 左sa 之si 寸su 世se 曽so 太ta 知ti 川tu 天te 止to 奈na 仁ni 奴nu 祢ne 乃no
    波pa 比pi 不pu 部pe 保po 末ma 美mi 武mu 女me 毛mo 也ja 由ju 与jo 良ra 利ri 留ru 礼re 呂ro 和wa 為wi 恵we 遠wo'''
HANGUL = ('ㄱk ㄲkʼ ㄴn ㄷt ㄹl ㅁm ㅂp ㅅs ㅆz ㅇŋ ㅈtɕ ㅊtɕʰ ㅋkʰ ㅌtʰ ㅍpʰ ㅎh',
          'ㅏa ㅐɛ ㅓʌ ㅔe ㅗo ㅚø ㅜu ㅟy ㅡɯ ㅣi ㅑ- ㅒ- ㅕ- ㅖ- ㅘ- ㅛ- ㅝ- ㅠ-')
# signs by Gardiner number: sounds, pairs of sounds, and the silent signs that class a word's meaning
HIEROGLYPHS = ('''G1 ʔ M17 j D36 ʕ G43 w D58 b Q3 p I9 f G17 m N35 n D21 r E23 l O4 h V28 ħ AA1 x F32 ç S29 s O34 z N37 ʃ N29 q
    V31 k W11 ɡ X1 t V13 tʃ D46 d I10 dʒ''', 'mn Y5 ms F31 nb V30 wr G36 mr U6 sw M23 tj U33 kʔ D28 sʔ G39 pʔ G40',
    {'man': 'A1', 'woman': 'B1', 'child': 'A17', 'ruler': 'A42', 'animal': 'F27', 'bird': 'G38', 'tree': 'M1', 'plant': 'M2',
     'food': 'X2', 'body': 'F51', 'wood': 'M3', 'metal': 'T30', 'vessel': 'W22', 'cloth': 'S28', 'building': 'O1',
     'street': 'N31', 'boat': 'P1', 'writing': 'Y1', 'fire': 'Q7', 'stone': 'O39', 'hills': 'N25', 'water': 'N35A',
     'star': 'N14', 'town': 'O49', 'motion': 'D54', 'sight': 'D4', 'speech and feeling': 'A2', 'force': 'D40', 'quality': 'Y2'},
    {'plural': 'Z2', 'word sign': 'Z1'}, {'house': 'O1', 'eye': 'D4', 'mouth': 'D21', 'sun': 'N5', 'star': 'N14', 'hand': 'D46',
                                          'head': 'D1', 'face': 'D2', 'leg': 'D56', 'ship': 'P1', 'mountain': 'N26', 'bird': 'G38', 'road': 'N31'})
CUNEIFORM = ({'man': 'LU2', 'woman': 'SAL', 'ruler': 'LUGAL', 'animal': 'UR', 'bird': 'HU', 'tree': 'GISH', 'plant': 'U2', 'food': 'GAR',
              'body': 'UZU', 'wood': 'GISH', 'metal': 'URUDA', 'vessel': 'DUG', 'cloth': 'TUG2', 'building': 'E2', 'town': 'URU',
              'writing': 'DUB', 'stone': 'NI UD', 'hills': 'KUR', 'water': 'A', 'star': 'AN THREE TIMES', 'boat': 'GISH MA2', 'street': 'KASKAL',
              'child': 'TUR', 'fire': 'NE'},
             {'king': 'LUGAL', 'house': 'E2', 'mountain': 'KUR', 'star': 'AN THREE TIMES', 'city': 'URU', 'dog': 'UR', 'ship': 'MA2', 'hand': 'SHU',
              'eye': 'IGI', 'mouth': 'KA', 'big': 'GAL', 'small': 'TUR', 'tablet': 'DUB', 'pot': 'DUG', 'road': 'KASKAL', 'tree': 'GISH',
              'man': 'LU2', 'woman': 'SAL', 'give': 'SUM', 'snake': 'MUSH'})
# scripts nobody can read, or whose signs are given meanings here by the generator
INVENTED_SYLLABARIES = {'linear a': 'LINEAR A SIGN ', 'cypro-minoan': 'CYPRO-MINOAN SIGN ', 'nushu': 'NUSHU CHARACTER-'}
INVENTED_LOGOGRAPHIES = {'anatolian hieroglyphs': (0x14400, 583), 'tangut': (0x17000, 1500)}  # first sign, how many
INVENTED_ALPHABETS = {'phaistos disc': ''.join(chr(0x101D0 + i) for i in range(45)),
                      'braille': ''.join(chr(0x2801 + i) for i in range(63)),
                      'alchemical': ''.join(chr(0x1F700 + i) for i in range(110)),
                      'shapes': '▲△▼▽◆◇●○■□★☆◐◑◒◓◢◣◤◥◧◨◩◪◭◮◴◵◶◷◰◱◲◳⬟⬠⬡⬢⬣⬤⬥⬦⬧⬨'}
# word dividers; '' is running text with no spaces
DIVIDERS = {'phoenician': '𐤟', 'ugaritic': '𐎟', 'old persian': '𐏐', 'runes': '᛫', 'ethiopic': '፡', 'linear b': '𐄁',
            'old italic': '·', 'samaritan': '࠰', 'old turkic': '⁚', 'avestan': '⸱', 'old south arabian': '𐩽',
            'hiragana': '', 'katakana': '', 'thai': '', 'hieroglyphs': '', 'chinese': '', 'manyogana': '', 'kanji and kana': '',
            'javanese': '', 'balinese': '', 'tangut': '', 'nushu': '', 'brahmi': '', 'kharoshthi': ''}
