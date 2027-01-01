"""The English words the generator draws on, by meaning. Chosen by hand from the WordNet candidates
(wordnet_candidates.py): common, mostly one meaning, countable if a noun. build_data.py adds their inflected forms
and drops any whose forms would make English ambiguous (sheep/sheep, hit/hit)."""

NOUNS = {
    'person': '''friend soldier child boy woman man wife mother officer girl patient doctor father husband student brother
        sister son daughter artist teacher writer worker manager farmer citizen guest customer painter leader salesman
        player historian expert coach scholar professor king queen hero director editor driver linguist baby stranger
        philosopher musician lawyer guard poet actor engineer teenager prisoner thief reporter priest minister servant
        producer politician mayor governor cowboy banker architect visitor merchant dancer carpenter scientist potter
        messenger hunter foreigner clerk athlete ambassador uncle aunt senator judge fisherman critic bishop trader pianist
        monk nun magician tailor baker butcher gymnast grocer cousin widow waiter sailor singer sculptor spy guide
        journalist gardener explorer dentist designer nurse miner neighbor plumber astronaut pilot wizard witch knight
        prince princess emperor chief elder orphan twin beggar barber blacksmith shepherd librarian detective surgeon
        chemist juggler clown drummer weaver tourist runner swimmer voter inventor translator pirate giant''',
    'animal': '''dog cat horse cow snake rabbit monkey pig goat rat lamb bull toad squirrel tortoise mule fox elephant
        buffalo pony panther lion frog bat donkey camel bear wolf tiger deer leopard giraffe zebra kangaroo otter beaver
        hedgehog lizard crocodile turtle whale dolphin seal shark octopus crab lobster spider ant bee beetle butterfly
        moth worm snail scorpion grasshopper puppy kitten calf hamster hippopotamus koala''',
    'bird': '''bird hen rooster duck goose pigeon owl eagle hawk crow raven swan parrot penguin peacock turkey sparrow
        seagull woodpecker falcon vulture pelican ostrich flamingo''',
    'plant': '''tree flower leaf seed root vine willow bush pine oak rose weed cactus mushroom branch thorn petal fern
        bamboo tulip palm''',
    'food': '''sandwich egg orange lemon biscuit pear loaf potato pie melon grape tomato onion carrot cabbage pumpkin
        apple banana cherry peach plum coconut cake pancake sausage cookie bean nut pepper radish cucumber berry olive
        dumpling noodle''',
    'body': '''eye hand head face arm leg shoulder lip finger knee mouth tooth ear neck nose stomach tongue toe bone
        elbow beard ankle thumb wing tail claw horn feather paw hoof''',
    'tool': '''hammer saw needle brush broom shovel rope chain nail lever wheel lamp candle torch mirror comb ladder key
        lock button pen pencil camera telescope microscope compass thermometer computer telephone radio clock bell engine
        machine pump pulley hook net plow fork spoon scale ruler tape umbrella''',
    'weapon': '''knife sword spear arrow axe shield cannon dagger bow''',
    'vessel': '''cup bottle pot bowl plate basket bag box barrel jar bucket vase kettle tray suitcase trunk drawer
        envelope wallet pitcher''',
    'clothing': '''hat coat shoe shirt dress glove sock belt scarf jacket boot sandal ring necklace bracelet crown mask
        uniform apron helmet sweater veil cape button''',
    'furniture': '''bed chair table desk shelf sofa bench stool carpet curtain pillow blanket cupboard mattress cradle''',
    'building': '''house school hospital church temple castle palace tower barn hotel restaurant theater library museum
        prison factory shop kitchen cottage cabin tent stable bakery office studio garage cellar attic lighthouse
        monastery stadium hut farm mill''',
    'structure': '''door window wall roof gate fence bridge road street stairway corridor tunnel chimney balcony fountain
        statue monument dam canal harbor ditch pillar staircase floor path''',
    'vehicle': '''car ship boat train truck bicycle wagon airplane bus taxi rocket sled raft canoe tractor ambulance
        helicopter submarine carriage ferry''',
    'writing': '''word name question letter list report song book story page newspaper poem novel message contract map
        photograph painting drawing ticket stamp diary dictionary recipe riddle joke speech sentence chapter essay
        magazine sign menu password title legend hymn''',
    'idea': '''idea plan theory method dream secret rule law lesson problem answer goal reason custom skill habit
        mistake promise doubt opinion belief memory choice number language game puzzle law duty''',
    'event': '''battle war wedding festival storm earthquake fire accident funeral concert journey race election party
        meeting celebration trial ceremony eclipse flood tournament harvest dance parade robbery holiday''',
    'landform': '''stone mountain hill valley cave island desert field cliff beach rock canyon volcano plain meadow
        forest garden jungle crater dune pebble crystal diamond orchard park''',
    'water': '''river sea lake ocean pond stream well swamp waterfall wave puddle bay glacier''',
    'sky': '''star cloud moon planet comet rainbow shadow sunrise''',
    'group': '''army team crowd family tribe village city country kingdom club orchestra company government committee
        herd flock council town''',
    'art': '''drum flute guitar piano violin trumpet harp bell doll toy kite puppet ball coin flag gift medal jewel
        sculpture statue''',
}

# Transitive verbs by what they can take as an object ('any' thing, a 'living' being, 'food', something 'concrete'
# one can handle, something 'abstract' one can think or say). Subjects are living beings unless listed in THINGS_TOO.
TRANSITIVE = {
    'any': '''see find remember forget describe mention ignore choose lose draw need want discuss protect discover
        recognize notice examine watch expect imagine paint photograph admire praise destroy fear love hate study prefer
        recommend compare''',
    'living': '''follow help call thank greet hug teach chase visit feed wake rescue trust obey marry blame warn
        frighten surprise comfort invite envy forgive arrest join lead fight punish kiss scold tickle defeat convince
        bother hire pity interview accuse bless train tease welcome annoy recruit salute bite save''',
    'food': '''eat cook taste swallow bake peel chew smell''',
    'concrete': '''carry hold break wash hide catch push pull lift touch drop kick repair clean buy sell steal bring burn
        bury throw build move open close collect count wrap polish cover measure tie polish weigh decorate grab climb
        scratch wipe shake squeeze roll fold bend crush sew own borrow''',
    'abstract': '''understand explain believe learn accept reject change question finish begin plan repeat reveal
        translate write solve improve regret prepare''',
}
DITRANSITIVE = '''give show send lend offer sell throw bring hand mail'''
# Intransitive verbs: 'act' (the subject does it) and 'undergo' (it happens to the subject), which active-stative
# languages mark differently.
INTRANSITIVE = {
    'act': '''run sing swim dance laugh jump work walk talk shout smile wait pray travel play speak crawl march whisper
        whistle cough listen complain yawn nod dive kneel bow hurry wander return leave hunt fish skate argue cry fly''',
    'undergo': '''sleep fall die faint shiver arrive disappear appear grow blush bleed sneeze starve stumble suffer
        recover sweat tremble drown age''',
}
# verbs whose subject may also be a thing, and those for which it usually is one
THINGS_TOO = '''fall disappear appear arrive move return frighten surprise annoy bother protect cover change destroy
    touch grow help'''

ADJECTIVES = '''big small old young new red white black green blue yellow quick slow tired heavy light long short tall wide
    narrow wet dry hot cold warm strong weak quiet loud beautiful ugly rich poor happy sad angry hungry thirsty brave
    clever foolish famous strange round flat sharp soft hard smooth rough clean dirty empty full deep shallow bright dark
    sweet bitter sour thick thin lazy gentle cruel honest proud shy curious careful busy lonely sick healthy dangerous
    safe cheap expensive ancient modern holy simple important lucky golden silver wooden broken golden secret wild tame
    nervous polite rude calm jealous generous greedy noisy colorful tiny huge blind bald pale'''

# Chinese characters for words, used by the scripts that write meanings. (Hanzi/Kanji with the usual sense.)
HAN = '''man:男 woman:婦 child:子 king:王 farmer:農 soldier:兵 teacher:師 doctor:醫 father:父 mother:母 friend:友 brother:兄
    sister:姉 husband:夫 wife:妻 guest:客 thief:盗 hunter:猟 priest:僧 poet:詩 queen:妃 servant:僕 dog:犬 cat:猫 horse:馬 cow:牛
    snake:蛇 rabbit:兎 monkey:猿 pig:豚 goat:羊 rat:鼠 fox:狐 elephant:象 tiger:虎 bear:熊 wolf:狼 deer:鹿 frog:蛙 turtle:亀
    whale:鯨 bee:蜂 ant:蟻 butterfly:蝶 bird:鳥 hen:鶏 duck:鴨 crow:烏 hawk:鷹 tree:樹 flower:花 leaf:葉 seed:種 root:根 pine:松
    willow:柳 bamboo:竹 apple:林 pear:梨 peach:桃 plum:梅 egg:卵 cake:餅 bean:豆 melon:瓜 eye:目 hand:手 head:頭 face:顔 mouth:口
    ear:耳 nose:鼻 tongue:舌 bone:骨 tooth:歯 finger:指 horn:角 tail:尾 knife:刀 sword:剣 arrow:矢 bow:弓 axe:斧 spear:槍 shield:盾
    needle:針 rope:縄 key:鍵 lamp:灯 mirror:鏡 clock:時 bell:鐘 wheel:輪 net:網 cup:杯 bottle:瓶 pot:鍋 bowl:碗 plate:皿 box:箱
    bag:袋 barrel:樽 hat:帽 coat:衣 shoe:靴 belt:帯 crown:冠 bed:床 chair:椅 table:卓 house:家 school:校 temple:寺 castle:城
    palace:宮 tower:塔 shop:店 door:戸 window:窓 wall:壁 gate:門 bridge:橋 road:道 car:車 ship:船 boat:舟 word:語 name:名
    letter:信 book:本 song:歌 page:頁 map:図 story:話 question:問 law:法 dream:夢 idea:想 plan:計 number:数 battle:戦 storm:嵐
    fire:火 stone:石 mountain:山 hill:丘 valley:谷 cave:洞 island:島 field:畑 forest:森 garden:園 river:川 sea:海 lake:湖 pond:池
    well:井 wave:波 star:星 cloud:雲 moon:月 rainbow:虹 shadow:影 army:軍 village:村 city:市 country:国 drum:鼓 flute:笛 coin:銭
    see:見 find:探 remember:憶 forget:忘 choose:選 lose:失 draw:描 love:愛 hate:憎 fear:恐 follow:従 help:助 call:呼 teach:教
    chase:追 visit:訪 save:救 fight:闘 eat:食 cook:煮 taste:味 carry:運 hold:持 break:破 wash:洗 hide:隠 push:押 pull:引
    lift:上 touch:触 throw:投 buy:買 sell:売 steal:偸 burn:焼 bury:埋 build:建 open:開 close:閉 count:算 write:書 learn:学
    understand:解 explain:説 give:與 show:示 send:送 lend:貸 run:走 sing:唱 swim:泳 dance:舞 laugh:笑 walk:歩
    wait:待 pray:祈 travel:旅 cry:泣 fly:飛 listen:聴 sleep:眠 fall:落 die:死 arrive:着 grow:育 big:大 small:小 old:老 young:若
    new:新 red:赤 white:白 black:黒 green:緑 blue:青 yellow:黄 quick:速 slow:遅 heavy:重 light:軽 long:長 short:短 tall:高
    wide:広 narrow:狭 wet:湿 dry:乾 hot:熱 cold:寒 warm:温 strong:強 weak:弱 quiet:静 beautiful:麗 rich:富 poor:貧 happy:喜
    sad:悲 angry:怒 strange:怪 round:丸 flat:平 sharp:鋭 hard:硬 deep:深 dark:暗 bright:明 sweet:甘 bitter:苦 thick:厚 thin:薄
    be:是'''
HAN_GRAMMAR = {'plural': '們', 'dual': '雙', 'few': '些', 'definite': '其', 'past': '了', 'yesterday': '昨', 'long ago': '昔',
               'future': '將', 'ongoing': '在', 'negation': '不', 'question': '嗎', 'relative': '的', 'possession': '之',
               'they say': '聞', 'it seems': '似', 'in': '於', 'with': '以', 'for': '爲', 'from': '自', 'to': '給',
               'this': '此', 'that': '彼', 'I': '吾', 'we': '咱', 'you': '汝', 'you and I': '倆', 'they and I': '俺'}
HAN_NUMBERS = '一二三四五六七八九十'
