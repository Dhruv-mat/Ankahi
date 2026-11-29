"""Builds eval/personal_sentences.csv and eval/phrase_bank.csv (committed: text only, no recordings).

Personalise set: a category-balanced pick of 90 hi + 90 en everyday sentences from the hand-written corpus
eval/synthetic_sentences/{hi,en}.jsonl, plus 20 name sentences templated at run time
({N}=your name, {F1}/{F2}=family names). Hindi keeps the Devanagari text as the hidden scoring reference
and shows a Roman (Hinglish) form plus a small English meaning.

    py -3.11 -m uv run python scripts/build_personal_sentences.py
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUOTA = {"needs": 13, "symptoms": 13, "medicine": 9, "clinical": 9, "family": 11, "daily": 13, "emotion": 9, "numbers": 7, "social": 6}

HI = """
तकिया ठीक कर दो। | Takiya theek kar do. | Fix the pillow.
ज़रा सहारा देना। | Zara sahaara dena. | Give me a little support.
बेडपैन जल्दी लाओ। | Bedpan jaldi lao. | Bring the bedpan quickly.
गिलास पकड़ा दो। | Glass pakda do. | Hand me the glass.
मेरा मोबाइल देना। | Mera mobile dena. | Give me my mobile.
खिड़की थोड़ी खोल दो, घुटन हो रही है। | Khidki thodi khol do, ghutan ho rahi hai. | Open the window a little, it feels stuffy.
कोई मुझे पकड़ कर शौचालय तक ले चलो। | Koi mujhe pakad kar shauchalay tak le chalo. | Someone hold me and take me to the toilet.
पैरों पर ये शॉल डाल दो। | Pairon par ye shawl daal do. | Put this shawl over my feet.
मशीन वाली कान की बैटरी बदल दो। | Machine wali kaan ki battery badal do. | Change the battery of my hearing machine.
मेरे पैर लटका दो, थोड़ी देर ऐसे बैठूँगा। | Mere pair latka do, thodi der aise baithunga. | Let my legs hang down, I'll sit like this a while.
चादर बदलने के बाद मुझे सीधा लिटा देना। | Chaadar badalne ke baad mujhe seedha lita dena. | After changing the sheet, lay me flat.
मेरी डायरी और पेन दराज़ से निकाल दो। | Meri diary aur pen draaz se nikaal do. | Take my diary and pen out of the drawer.
कमरे में अगरबत्ती की ख़ुशबू कर दो। | Kamre mein agarbatti ki khushboo kar do. | Fill the room with incense scent.
सिर भारी है। | Sir bhaari hai. | My head feels heavy.
घुटना फिर सूज गया। | Ghutna phir sooj gaya. | My knee has swollen again.
पेट में मरोड़ है। | Pet mein marod hai. | I have cramps in my stomach.
अभी दर्द नहीं है। | Abhi dard nahin hai. | There's no pain right now.
गैस बन रही है। | Gas ban rahi hai. | I'm getting gas.
परसों शाम से ही थोड़ा-थोड़ा बुखार है। | Parson shaam se hi thoda-thoda bukhaar hai. | I've had a slight fever since the evening before yesterday.
कभी गर्मी लगती है, कभी कँपकँपी। | Kabhi garmi lagti hai, kabhi kanpkanpi. | Sometimes I feel hot, sometimes shivery.
कब्ज़ की वजह से पेट भारी रहता है। | Kabz ki wajah se pet bhaari rehta hai. | My stomach stays heavy because of constipation.
दाँत में ठंडा-गरम लगता है। | Daant mein thanda-garam lagta hai. | My tooth is sensitive to hot and cold.
पढ़ते समय अक्षर दो-दो दिखते हैं। | Padhte samay akshar do-do dikhte hain. | Letters look double while reading.
मसूड़ों से ब्रश करते वक़्त खून आता है। | Masooron se brush karte waqt khoon aata hai. | My gums bleed while brushing.
दवा निगलते ही खाँसी का दौरा पड़ता है। | Dawa nigalte hi khaansi ka daura padta hai. | I have a coughing fit as soon as I swallow medicine.
बार-बार पेशाब जाना पड़ता है, रात में भी। | Baar-baar peshaab jaana padta hai, raat mein bhi. | I have to pass urine often, even at night.
आधी गोली या पूरी? | Aadhi goli ya poori? | Half a tablet or a whole one?
चबाना मत, निगलना। | Chabaana mat, nigalna. | Don't chew, swallow.
दूध के साथ नहीं। | Doodh ke saath nahin. | Not with milk.
गोली गले में अटकी। | Goli gale mein atki. | The tablet is stuck in my throat.
खाने से पहले लेनी है या बाद में? | Khaane se pehle leni hai ya baad mein? | Before food or after?
दर्द की दवा अब असर नहीं कर रही। | Dard ki dawa ab asar nahin kar rahi. | The painkiller isn't working now.
इन गोलियों से पेट में जलन होती है। | In goliyon se pet mein jalan hoti hai. | These tablets cause burning in my stomach.
पीली वाली गोली आधी तोड़ कर देनी है। | Peeli wali goli aadhi tod kar deni hai. | Break the yellow tablet in half and give it.
सिरदर्द के लिए एक क्रोसिन ले लूँ? | Sirdard ke liye ek Crocin le loon? | Shall I take a Crocin for the headache?
थोड़ा धीरे बोलिए। | Thoda dheere boliye. | Please speak a little slower.
बुख़ार कितना है? | Bukhaar kitna hai? | How high is the fever?
बीपी कितना है? | BP kitna hai? | What is the BP?
माफ़ कीजिए, आपकी बात पूरी सुनाई नहीं दी। | Maaf kijiye, aapki baat poori sunaai nahin di. | Sorry, I didn't hear you fully.
जल्दबाज़ी मत कीजिए, मुझे पूरा समझना है। | Jaldbaazi mat kijiye, mujhe poora samajhna hai. | Don't rush, I want to understand fully.
लिख कर दे दीजिए, मुझे याद नहीं रहेगा। | Likh kar de dijiye, mujhe yaad nahin rahega. | Please write it down, I won't remember.
डॉक्टर साहब, ये रिपोर्ट नॉर्मल है या नहीं? | Doctor saab, ye report normal hai ya nahin? | Doctor, is this report normal or not?
पट्टी कितने दिन बाद खुलेगी? | Patti kitne din baad khulegi? | After how many days will the bandage come off?
क्या मुझे खाने की नली लगेगी? | Kya mujhe khaane ki nali lagegi? | Will I need a feeding tube?
बिट्टू आया क्या? | Bittu aaya kya? | Has Bittu come?
बच्चे कैसे हैं? | Bachche kaise hain? | How are the kids?
गोलू सो गया? | Golu so gaya? | Did Golu fall asleep?
सुनीता, इधर आओ। | Sunita, idhar aao. | Sunita, come here.
अंजलि ने कहा था बारह बजे तक आएगी। | Anjali ne kaha tha baarah baje tak aayegi. | Anjali said she'd come by twelve.
कविता, घर जाकर आराम करो, यहाँ नर्स है। | Kavita, ghar jaakar aaram karo, yahaan nurse hai. | Kavita, go home and rest, the nurse is here.
अर्जुन अभी भी पुणे में है क्या? | Arjun abhi bhi Pune mein hai kya? | Is Arjun still in Pune?
बहू नेहा ही सब संभाल रही है। | Bahu Neha hi sab sambhaal rahi hai. | Daughter-in-law Neha is handling everything.
राहुल, क्रिकेट का स्कोर पढ़कर सुनाओ। | Rahul, cricket ka score padhkar sunao. | Rahul, read out the cricket score.
गीता मौसी कल कढ़ी चावल लेकर आएँगी। | Geeta mausi kal kadhi chawal lekar aayengi. | Geeta aunty will bring kadhi chawal tomorrow.
सिमरन से कहो शादी की फ़ोटो भेज दे। | Simran se kaho shaadi ki photo bhej de. | Tell Simran to send the wedding photos.
अदरक वाली चाय। | Adrak wali chai. | Ginger tea.
बारिश हो रही है? | Baarish ho rahi hai? | Is it raining?
भजन लगा दो। | Bhajan laga do. | Play a bhajan.
धूप निकली है। | Dhoop nikli hai. | The sun is out.
रात को दही-चावल खा सकता हूँ क्या? | Raat ko dahi-chawal kha sakta hoon kya? | Can I have curd rice at night?
चाय में चीनी आधा चम्मच ही डालना। | Chai mein cheeni aadha chammach hi daalna. | Put only half a spoon of sugar in the tea.
बहुत गर्मी है, एसी चला दो। | Bahut garmi hai, AC chala do. | It's very hot, turn on the AC.
अख़बार की सुर्ख़ियाँ पढ़कर सुना दो। | Akhbaar ki surkhiyaan padhkar suna do. | Read out the newspaper headlines.
सेब छोटे टुकड़ों में काट दो। | Seb chhote tukdon mein kaat do. | Cut the apple into small pieces.
मेरा पसंदीदा सीरियल रात नौ बजे आता है। | Mera pasandeeda serial raat nau baje aata hai. | My favourite serial comes at nine at night.
अगले हफ़्ते दिवाली है ना? | Agle hafte Diwali hai na? | Diwali is next week, right?
मैं चम्मच से नहीं, हाथ से खाता हूँ। | Main chammach se nahin, haath se khaata hoon. | I eat with my hand, not a spoon.
सुबह-सुबह तुलसी को जल चढ़ाना है। | Subah-subah Tulsi ko jal chadhaana hai. | I must offer water to the Tulsi early in the morning.
डर लग रहा है। | Dar lag raha hai. | I'm feeling scared.
आज मन अच्छा है। | Aaj man achha hai. | I'm in a good mood today.
सब ठीक हो जाएगा। | Sab theek ho jaayega. | Everything will be fine.
रोना आ रहा है। | Rona aa raha hai. | I feel like crying.
थोड़ा सब्र रखो, मेरे शब्द धीरे निकलते हैं। | Thoda sabr rakho, mere shabd dheere nikalte hain. | Be a little patient, my words come out slowly.
गुस्सा तुम पर नहीं, इस हालत पर है। | Gussa tum par nahin, is haalat par hai. | The anger isn't at you, it's at this condition.
यहाँ की सारी नर्सों का दिल से शुक्रिया। | Yahaan ki saari nurson ka dil se shukriya. | Heartfelt thanks to all the nurses here.
मुश्किल है, पर मैं कोशिश कर रहा हूँ। | Mushkil hai, par main koshish kar raha hoon. | It's hard, but I'm trying.
भगवान पर भरोसा है, वो सब संभाल लेगा। | Bhagwaan par bharosa hai, woh sab sambhaal lega. | I trust God, he'll take care of everything.
दस मिनट रुको। | Das minute ruko. | Wait ten minutes.
साढ़े सात बजे। | Saadhe saat baje. | At half past seven.
छह बजे उठाना। | Chhah baje uthaana. | Wake me at six.
दो महीने पहले पहला दौरा पड़ा था। | Do mahine pehle pehla daura pada tha. | The first attack was two months ago.
कमरे का एक दिन का किराया कितना है? | Kamre ka ek din ka kiraaya kitna hai? | What is the room rent for one day?
हर आठ घंटे में दो गोली। | Har aath ghante mein do goli. | Two tablets every eight hours.
घर का पता है बयालीस बी, गांधी नगर। | Ghar ka pata hai bayaalis B, Gandhi Nagar. | Home address is 42 B, Gandhi Nagar.
माफ़ कीजिए, ग़लती हो गई। | Maaf kijiye, galti ho gayi. | Sorry, I made a mistake.
शायद बाद में। | Shaayad baad mein. | Maybe later.
एक मिनट रुकिए। | Ek minute rukiye. | Wait a minute.
हाँ, बिल्कुल सही। | Haan, bilkul sahi. | Yes, absolutely right.
जन्मदिन मुबारक हो, बेटा। | Janmadin mubaarak ho, beta. | Happy birthday, son.
रुको, मेरी बात पूरी होने दो। | Ruko, meri baat poori hone do. | Wait, let me finish what I'm saying.
"""

# {N} = the speaker's name, {F1}/{F2} = family names (filled at run time by ankahi/api/record.py)
NAMES = [
    ("hi", "{N} थक गया है।", "{N} thak gaya hai.", "{N} is tired."),
    ("en", "{N} is tired.", "", ""),
    ("hi", "{F1} को फ़ोन लगाओ।", "{F1} ko phone lagao.", "Call {F1}."),
    ("en", "Please call {F1}.", "", ""),
    ("hi", "मेरा नाम {N} है।", "Mera naam {N} hai.", "My name is {N}."),
    ("en", "My name is {N}.", "", ""),
    ("hi", "{F2} से कहो मुझे दवा चाहिए।", "{F2} se kaho mujhe dawa chahiye.", "Tell {F2} I need my medicine."),
    ("en", "Tell {F2} I'm okay.", "", ""),
    ("hi", "{N} को पानी चाहिए।", "{N} ko paani chahiye.", "{N} needs water."),
    ("en", "{N} needs some water.", "", ""),
    ("hi", "{F1}, इधर आओ।", "{F1}, idhar aao.", "{F1}, come here."),
    ("en", "Has {F2} called?", "", ""),
    ("hi", "{N} को आराम करने दो।", "{N} ko aaram karne do.", "Let {N} rest."),
    ("en", "{N} wants to rest.", "", ""),
    ("hi", "{F2} को बता दो कि मैं ठीक हूँ।", "{F2} ko bata do ki main theek hoon.", "Tell {F2} that I'm fine."),
    ("en", "{F1}, please sit with me.", "", ""),
    ("hi", "{F1} से कहो मेरा चश्मा दे दे।", "{F1} se kaho mera chashma de de.", "Ask {F1} to give me my glasses."),
    ("en", "Ask {F2} to come here.", "", ""),
    ("hi", "{F2}, मेरे पास बैठो।", "{F2}, mere paas baitho.", "{F2}, sit with me."),
    ("en", "Give {F1} the message.", "", ""),
]

PHRASES = [  # (lang, text, roman, meaning)
    ("hi", "मुझे दर्द हो रहा है।", "Mujhe dard ho raha hai.", "I am in pain."),
    ("en", "Turn on the fan.", "", ""),
    ("hi", "मुझे पानी चाहिए।", "Mujhe paani chahiye.", "I need water."),
    ("en", "Call {F1}.", "", ""),
    ("hi", "मुझे बाथरूम जाना है।", "Mujhe bathroom jaana hai.", "I need to go to the bathroom."),
    ("en", "{N} is tired.", "", ""),
    ("hi", "पंखा चला दो।", "Pankha chala do.", "Turn on the fan."),
    ("en", "I need some water.", "", ""),
    ("hi", "मुझे नींद आ रही है।", "Mujhe neend aa rahi hai.", "I am feeling sleepy."),
    ("en", "Please call the nurse.", "", ""),
    ("hi", "डॉक्टर को बुलाओ।", "Doctor ko bulao.", "Call the doctor."),
    ("en", "I am in pain.", "", ""),
    ("hi", "मुझे भूख लगी है।", "Mujhe bhookh lagi hai.", "I am hungry."),
    ("en", "I need to use the toilet.", "", ""),
    ("hi", "मेरी दवा कहाँ है?", "Meri dawa kahaan hai?", "Where is my medicine?"),
    ("en", "I'm feeling cold.", "", ""),
    ("hi", "{N} थक गया है।", "{N} thak gaya hai.", "{N} is tired."),
    ("en", "Please turn off the light.", "", ""),
    ("hi", "थोड़ा धीरे बोलिए।", "Thoda dheere boliye.", "Please speak a little slower."),
    ("en", "Can you help me sit up?", "", ""),
    ("hi", "मुझे ठंड लग रही है।", "Mujhe thand lag rahi hai.", "I am feeling cold."),
    ("en", "I'm hungry.", "", ""),
    ("hi", "{F2} को बुलाओ।", "{F2} ko bulao.", "Call {F2}."),
    ("en", "Thank you very much.", "", ""),
    ("hi", "मेरी साँस फूल रही है।", "Meri saans phool rahi hai.", "I am out of breath."),
    ("en", "Where is my medicine?", "", ""),
    ("hi", "धन्यवाद, बहुत शुक्रिया।", "Dhanyavaad, bahut shukriya.", "Thank you, many thanks."),
    ("en", "Tell {F2} I'm okay.", "", ""),
    ("hi", "{F1}, मेरे पास बैठो।", "{F1}, mere paas baitho.", "{F1}, sit with me."),
    ("en", "I can't breathe properly.", "", ""),
]


def pick(lang: str) -> list[dict]:
    path = ROOT / "eval" / "synthetic_sentences" / f"{lang}.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    out = []
    for cat, n in QUOTA.items():
        rs = [r for r in rows if r["category"] == cat and 3 <= r["n_words"] <= 8]
        step = len(rs) / n
        out += [rs[int(i * step)] for i in range(n)]
    return out


def main() -> None:
    hi_map = {}
    for line in HI.strip().splitlines():
        d, r, m = (p.strip() for p in line.split("|"))
        hi_map[d] = (r, m)
    assert len(hi_map) == 90 and all(r["text"] in hi_map for r in pick("hi")), "romanisation table out of sync"
    rows = []
    for lang in ("hi", "en"):
        for r in pick(lang):
            roman, meaning = hi_map[r["text"]] if lang == "hi" else (r["text"], "")
            rows.append({"id": f"p_{r['id']}", "lang": lang, "text": r["text"], "roman": roman, "meaning": meaning,
                         "category": r["category"], "has_name": "no"})
    for i, (lang, text, roman, meaning) in enumerate(NAMES, 1):
        rows.append({"id": f"pn_{i:02d}", "lang": lang, "text": text, "roman": roman or text, "meaning": meaning,
                     "category": "names", "has_name": "yes"})
    with (ROOT / "eval" / "personal_sentences.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "lang", "text", "roman", "meaning", "category", "has_name"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with (ROOT / "eval" / "phrase_bank.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "lang", "text", "roman", "meaning"], lineterminator="\n")
        w.writeheader()
        for i, (lang, text, roman, meaning) in enumerate(PHRASES, 1):
            w.writerow({"id": f"pb{i:02d}", "lang": lang, "text": text, "roman": roman or text, "meaning": meaning})
    print(len(rows), "personal rows;", len(PHRASES), "phrases")


if __name__ == "__main__":
    main()
