"""Builds eval/personal_sentences.csv (150 sentences, 20% held out) and eval/phrase_bank.csv (30 phrases).

Committed: text only, no recordings. Hindi keeps the Devanagari text as the hidden scoring reference and shows
a Roman form plus a small English meaning. Placeholders are filled at run time from the setup fields:
{NF}=full name, {N}=first name, {F1}/{F2}=family names (defaults Mummy / Papa).
`split` (train/test) is fixed here, stratified by language + category, and never shown to the user.

    py -3.11 -m uv run python scripts/build_personal_sentences.py
"""

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HI = """
introductions | मेरा नाम {NF} है। | Mera naam {NF} hai. | My name is {NF}.
introductions | मैं दिल्ली से आया हूँ। | Main Dilli se aaya hoon. | I have come from Delhi.
introductions | मैं एक विद्यार्थी हूँ। | Main ek vidyarthi hoon. | I am a student.
introductions | आपसे मिलकर अच्छा लगा। | Aapse milkar achha laga. | Nice to meet you.
introductions | नमस्ते, आप कैसे हैं? | Namaste, aap kaise hain? | Hello, how are you?
introductions | मैं हिंदी और अंग्रेज़ी बोलता हूँ। | Main Hindi aur Angrezi bolta hoon. | I speak Hindi and English.
introductions | मैं इंजीनियरिंग की पढ़ाई कर रहा हूँ। | Main engineering ki padhai kar raha hoon. | I am studying engineering.
introductions | ये मेरा छोटा सा परिवार है। | Ye mera chhota sa parivaar hai. | This is my small family.
introductions | मेरी उम्र बीस साल है। | Meri umra bees saal hai. | I am twenty years old.
introductions | आज मैं अकेला आया हूँ। | Aaj main akela aaya hoon. | Today I came alone.
introductions | मुझे कहानियाँ पढ़ना पसंद है। | Mujhe kahaaniyaan padhna pasand hai. | I like reading stories.
introductions | मैं पहली बार यहाँ आया हूँ। | Main pehli baar yahaan aaya hoon. | I am here for the first time.
introductions | सबको नमस्ते, मैं तैयार हूँ। | Sabko namaste, main taiyaar hoon. | Hello everyone, I am ready.
needs | मुझे थोड़ी चाय चाहिए। | Mujhe thodi chai chahiye. | I want some tea.
needs | कृपया खिड़की बंद कर दो। | Kripya khidki band kar do. | Please close the window.
needs | मुझे कंबल दे दो। | Mujhe kambal de do. | Give me a blanket.
needs | पंखा थोड़ा तेज़ कर दो। | Pankha thoda tez kar do. | Turn the fan up a little.
needs | मुझे खाना खाना है। | Mujhe khaana khaana hai. | I want to eat.
needs | मेरा चश्मा यहाँ ले आओ। | Mera chashma yahaan le aao. | Bring my glasses here.
needs | मुझे फ़ोन चार्ज करना है। | Mujhe phone charge karna hai. | I need to charge my phone.
needs | दरवाज़ा खोल दो, प्लीज़। | Darwaza khol do, please. | Open the door, please.
needs | मुझे थोड़ा आराम चाहिए। | Mujhe thoda aaraam chahiye. | I need some rest.
needs | मुझे एक गिलास ठंडा पानी दो। | Mujhe ek glass thanda paani do. | Give me a glass of cold water.
needs | मुझे दवाई के साथ दूध चाहिए। | Mujhe dawai ke saath doodh chahiye. | I need milk with my medicine.
needs | तकिया ऊँचा कर दो। | Takiya ooncha kar do. | Raise the pillow.
needs | मुझे थोड़ी देर अकेला छोड़ दो। | Mujhe thodi der akela chhod do. | Leave me alone for a while.
feelings | आज मैं बहुत खुश हूँ। | Aaj main bahut khush hoon. | I am very happy today.
feelings | मुझे थोड़ी थकान लग रही है। | Mujhe thodi thakaan lag rahi hai. | I feel a little tired.
feelings | मुझे चिंता हो रही है। | Mujhe chinta ho rahi hai. | I am feeling worried.
feelings | मुझे बहुत अकेलापन लग रहा है। | Mujhe bahut akelapan lag raha hai. | I feel very lonely.
feelings | मुझे गुस्सा आ रहा है। | Mujhe gussa aa raha hai. | I am feeling angry.
feelings | मुझे अब बेहतर महसूस हो रहा है। | Mujhe ab behtar mehsoos ho raha hai. | I feel better now.
feelings | मुझे नींद आ रही है। | Mujhe neend aa rahi hai. | I am feeling sleepy.
feelings | मैं आज थोड़ा उदास हूँ। | Main aaj thoda udaas hoon. | I am a little sad today.
feelings | मुझे आपकी बहुत याद आ रही है। | Mujhe aapki bahut yaad aa rahi hai. | I miss you a lot.
feelings | मुझे बहुत अच्छा लग रहा है। | Mujhe bahut achha lag raha hai. | I am feeling very good.
feelings | मैं बहुत घबराया हुआ हूँ। | Main bahut ghabraya hua hoon. | I am very nervous.
feelings | मुझे आप पर गर्व है। | Mujhe aap par garv hai. | I am proud of you.
feelings | मुझे बहुत राहत मिली। | Mujhe bahut raahat mili. | I felt a lot of relief.
questions | आप कहाँ जा रहे हैं? | Aap kahaan ja rahe hain? | Where are you going?
questions | आज खाने में क्या है? | Aaj khaane mein kya hai? | What is there to eat today?
questions | यह कौन सा दिन है? | Yeh kaun sa din hai? | What day is it?
questions | क्या आप मेरी मदद करेंगे? | Kya aap meri madad karenge? | Will you help me?
questions | मेरा फ़ोन कहाँ रखा है? | Mera phone kahaan rakha hai? | Where is my phone kept?
questions | आज डॉक्टर कब आएँगे? | Aaj doctor kab aayenge? | When will the doctor come today?
questions | क्या आज बारिश होगी? | Kya aaj baarish hogi? | Will it rain today?
questions | यह कितने का है? | Yeh kitne ka hai? | How much is this?
questions | क्या मैं घर जा सकता हूँ? | Kya main ghar ja sakta hoon? | Can I go home?
questions | आप आज कैसे हैं? | Aap aaj kaise hain? | How are you today?
questions | यहाँ से अस्पताल कितनी दूर है? | Yahaan se aspataal kitni door hai? | How far is the hospital from here?
questions | क्या आपने खाना खाया? | Kya aapne khaana khaaya? | Have you eaten?
numbers & times | अभी दो बजकर तीस मिनट हुए हैं। | Abhi do bajkar tees minute hue hain. | It is two thirty now.
numbers & times | मेरा कमरा नंबर बारह है। | Mera kamra number baarah hai. | My room number is twelve.
numbers & times | मुझे सात बजे उठा देना। | Mujhe saat baje utha dena. | Wake me at seven.
numbers & times | कल सुबह नौ बजे मिलते हैं। | Kal subah nau baje milte hain. | Let us meet at nine tomorrow morning.
numbers & times | मुझे दो रोटियाँ और एक कटोरी दाल दो। | Mujhe do rotiyaan aur ek katori daal do. | Give me two rotis and a bowl of dal.
numbers & times | मेरा फ़ोन नंबर नौ आठ सात छह है। | Mera phone number nau aath saat chhah hai. | My phone number is nine eight seven six.
numbers & times | आज तारीख पंद्रह नवंबर है। | Aaj tareekh pandrah November hai. | Today is the fifteenth of November.
numbers & times | दवाई दिन में तीन बार लेनी है। | Dawai din mein teen baar leni hai. | The medicine is to be taken three times a day.
numbers & times | शाम को छह बजे फ़ोन करना। | Shaam ko chhah baje phone karna. | Call at six in the evening.
numbers & times | मुझे बीस मिनट बाद जगाना। | Mujhe bees minute baad jagana. | Wake me after twenty minutes.
numbers & times | बस दस मिनट में पहुँच रहा हूँ। | Bas das minute mein pahunch raha hoon. | I will arrive in just ten minutes.
numbers & times | आज सुबह पाँच बजे नींद खुल गई। | Aaj subah paanch baje neend khul gayi. | I woke up at five this morning.
names | {F1} को फ़ोन लगा दो। | {F1} ko phone laga do. | Call {F1}.
names | {F2} कब आ रहे हैं? | {F2} kab aa rahe hain? | When is {F2} coming?
names | मैं {NF} बोल रहा हूँ। | Main {NF} bol raha hoon. | {NF} speaking.
names | {F1} और {F2} को बुलाओ। | {F1} aur {F2} ko bulao. | Call {F1} and {F2}.
names | {F2} से कहना मैं ठीक हूँ। | {F2} se kehna main theek hoon. | Tell {F2} I am fine.
names | {N} को पानी दो। | {N} ko paani do. | Give {N} water.
names | {F1} मेरे पास बैठो। | {F1} mere paas baitho. | {F1}, sit with me.
names | {F1} ने खाना बनाया है। | {F1} ne khaana banaya hai. | {F1} has cooked food.
names | {F2} मुझे लेने आएँगे। | {F2} mujhe lene aayenge. | {F2} will come to pick me up.
names | मुझे {F1} की बहुत याद आती है। | Mujhe {F1} ki bahut yaad aati hai. | I miss {F1} a lot.
names | {NF} को आराम की ज़रूरत है। | {NF} ko aaraam ki zaroorat hai. | {NF} needs rest.
names | {F2} को बताओ कि {N} जाग गया। | {F2} ko batao ki {N} jaag gaya. | Tell {F2} that {N} woke up.
"""

EN = """
introductions | My name is {NF}.
introductions | Nice to meet you, how are you?
introductions | I am a student at college.
introductions | I live in a small flat.
introductions | Good morning, I hope you are well.
introductions | I speak Hindi and English.
introductions | I am twenty years old.
introductions | This is my first time here.
introductions | I like listening to old songs.
introductions | I came here with my family.
introductions | I work with computers and software.
introductions | Thank you for coming to see me.
introductions | Please call me by my first name.
needs | I would like a cup of tea.
needs | Please bring me some warm water.
needs | Please open the window a little.
needs | I need a blanket, it is cold.
needs | Please turn the light down.
needs | I need to charge my phone.
needs | Please help me sit up.
needs | I would like something to eat.
needs | Please give me my glasses.
needs | Please pass me the remote control.
needs | I need a little more rest.
needs | Please move the chair closer.
needs | Bring me a glass of cold water.
feelings | I am feeling very happy today.
feelings | I feel tired and a bit weak.
feelings | I am worried about tomorrow.
feelings | I feel quite lonely tonight.
feelings | I am a little bit angry.
feelings | I feel much better now.
feelings | I am so sleepy right now.
feelings | I feel sad when it is quiet.
feelings | I really miss all of you.
feelings | I feel calm and relaxed today.
feelings | I am nervous about the test.
feelings | I am very proud of you.
feelings | I feel very grateful today.
questions | Where are you going now?
questions | What is for lunch today?
questions | What day is it today?
questions | Can you help me with this?
questions | Where did I keep my phone?
questions | When will the doctor come?
questions | Is it going to rain today?
questions | How much does this cost?
questions | Can I go home tomorrow?
questions | How are you feeling today?
questions | How far is the hospital from here?
questions | Have you had your dinner yet?
numbers & times | It is half past two now.
numbers & times | My room number is twelve.
numbers & times | Please wake me up at seven.
numbers & times | Let us meet at nine tomorrow.
numbers & times | I would like two rotis and dal.
numbers & times | My number is nine eight seven six.
numbers & times | Today is the fifteenth of November.
numbers & times | Take this medicine three times a day.
numbers & times | Please call me at six in the evening.
numbers & times | Wake me up in twenty minutes.
numbers & times | I will be there in ten minutes.
numbers & times | I woke up at five this morning.
names | Please call {F1} for me now.
names | When is {F2} coming to visit?
names | This is {NF} speaking.
names | Please call {F1} and {F2} here.
names | Tell {F2} that I am fine.
names | Give {N} a glass of water.
names | {F1}, please sit with me.
names | {F1} has cooked dinner for us.
names | {F2} will come to pick me up.
names | I miss {F1} very much.
names | {NF} needs some rest now.
names | Tell {F2} that {N} is awake.
"""

PHRASES = [  # (lang, Devanagari or English text, roman as given, meaning)
    ("en", "Hello, my name is Dhruv Mathur", "Hello, my name is Dhruv Mathur", ""),
    ("hi", "मुझे पानी चाहिए", "Mujhe paani chahiye", "I need water"),
    ("hi", "मुझे दर्द हो रहा है", "Mujhe dard ho raha hai", "I am in pain"),
    ("hi", "साँस लेने में तकलीफ़ हो रही है", "Saans lene mein takleef ho rahi hai", "I am having trouble breathing"),
    ("hi", "नर्स को बुलाओ", "Nurse ko bulao", "Call the nurse"),
    ("hi", "डॉक्टर को बुलाओ", "Doctor ko bulao", "Call the doctor"),
    ("hi", "मुझे वॉशरूम जाना है", "Mujhe washroom jaana hai", "I need to go to the washroom"),
    ("hi", "मुझे ठंड लग रही है", "Mujhe thand lag rahi hai", "I feel cold"),
    ("hi", "मुझे गर्मी लग रही है", "Mujhe garmi lag rahi hai", "I feel hot"),
    ("hi", "मेरी दवाई का टाइम हो गया", "Meri dawai ka time ho gaya", "It is time for my medicine"),
    ("hi", "पापा को कॉल करो", "Papa ko call karo", "Call Papa"),
    ("hi", "मम्मी को कॉल करो", "Mummy ko call karo", "Call Mummy"),
    ("hi", "मैं ठीक हूँ", "Main theek hoon", "I am fine"),
    ("hi", "हाँ", "Haan", "Yes"),
    ("hi", "नहीं", "Nahi", "No"),
    ("en", "Thank you", "Thank you", ""),
    ("en", "Please help me", "Please help me", ""),
    ("en", "I am hungry", "I am hungry", ""),
    ("en", "I can't sleep", "I can't sleep", ""),
    ("en", "Turn off the lights", "Turn off the lights", ""),
    ("en", "Turn on the fan", "Turn on the fan", ""),
    ("hi", "बेड ऊपर करो", "Bed upar karo", "Raise the bed"),
    ("hi", "मुझे बैठना है", "Mujhe baithna hai", "I want to sit"),
    ("hi", "मुझे लेटना है", "Mujhe letna hai", "I want to lie down"),
    ("hi", "क्या टाइम हुआ है", "Kya time hua hai", "What time is it"),
    ("hi", "मुझे डर लग रहा है", "Mujhe darr lag raha hai", "I am scared"),
    ("hi", "थोड़ा धीरे बोलिए", "Thoda dheere boliye", "Please speak a little slower"),
    ("hi", "फिर से बोलिए", "Phir se boliye", "Please say it again"),
    ("en", "I love you", "I love you", ""),
    ("hi", "मुझे घर जाना है", "Mujhe ghar jaana hai", "I want to go home"),
]


def parse() -> list[dict]:
    rows = []
    for lang, blob in (("hi", HI), ("en", EN)):
        n = 0
        for line in blob.strip().splitlines():
            parts = [x.strip() for x in line.split("|")]
            if lang == "hi":
                cat, text, roman, meaning = parts
            else:
                cat, text = parts
                roman, meaning = text, ""
            n += 1
            rows.append({"id": f"ps_{lang}_{n:03d}", "lang": lang, "category": cat, "text": text, "roman": roman,
                         "meaning": meaning, "has_name": "yes" if "{" in text else "no"})
    return rows


def assign(rows: list[dict]) -> None:
    """20% test, stratified by (lang, category); the seed fixes it for good."""
    rng = random.Random(20261129)
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["lang"], r["category"]), []).append(r)
    for g in groups.values():
        test = {x["id"] for x in rng.sample(g, round(len(g) * 0.2))}
        for r in g:
            r["split"] = "test" if r["id"] in test else "train"


def main() -> None:
    rows = parse()
    assign(rows)
    ntest = sum(r["split"] == "test" for r in rows)
    assert len(rows) == 150 and ntest == 30, (len(rows), ntest)
    with (ROOT / "eval" / "personal_sentences.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["id", "lang", "text", "roman", "meaning", "category", "has_name", "split"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    assert len(PHRASES) == 30
    with (ROOT / "eval" / "phrase_bank.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "lang", "text", "roman", "meaning"])
        for i, (lang, text, roman, meaning) in enumerate(PHRASES, 1):
            w.writerow([f"pb{i:02d}", lang, text, roman, meaning])
    print("personal:", len(rows), "test:", ntest, "phrases:", len(PHRASES))


if __name__ == "__main__":
    main()
