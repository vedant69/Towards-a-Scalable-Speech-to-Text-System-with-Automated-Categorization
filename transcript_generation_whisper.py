import os
import re
import whisper
import gridfs
import tempfile
from pymongo import MongoClient
from collections import Counter
from nltk.corpus import stopwords
import torch

# Extract main words from text
def extract_main_words(text, top_n=100):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    stopset = set(stopwords.words('english'))
    filtered_tokens = [tok for tok in tokens if tok not in stopset and tok.strip()]
    freq = Counter(filtered_tokens)
    most_common = freq.most_common(top_n)
    return [word for word, _ in most_common]

def auto_assign_label(main_words):

    educational_training_keywords = {
        "education","training","class","classes","school","academy","university","college","course","courses",
        "teacher","professor","lecture","lectures","homework","assignment","study","studies","research","knowledge",
        "seminar","campus","scholarship","degree","diploma","curriculum","textbook","syllabus","classroom","lesson",
        "tutor","tutoring","exam","exams","quiz","institution","faculty","elementary","secondary","primary",
        "highschool","dissertation","thesis","lab","library","book","department","graduation","postgraduate",
        "undergraduate","kindergarten","blackboard","chalk","lesson","lesson plan","educational","online learning",
        "distance learning","e-learning","schooling","sat","act","mooc","ged"
    }
    tutorials_keywords = {
        "tutorial","tutorials","how-to","guide","step-by-step","explanation","demonstration","demo","instructions",
        "manual","handbook","walkthrough","lesson","best","practices","examples","sample","practice",
        "methodology","process","procedure","workshop","webinar","presentation","reference","tips","tricks",
        "q&a","faqs","faq","learning","resources","documentation","cookbook","blueprint","outline","framework","notes",
        "summaries","guidebook","techniques","hands-on","demonstrate","snippet","cheatsheet","cheat-sheet",
        "screencast","video","explanations","tutorial doc"
    }
    meetings_keywords = {
        "meeting","meetings","conference","zoom","teams","google","meet","hangouts","agenda","minutes","discussion",
        "brainstorm","brainstorming","team","standup","board","committee","gathering","session",
        "townhall","forum","roundtable","collaboration","web","call","voice",
        "notes","follow-up","action","items","invite","participant","attendee","moderator","chairperson","facilitator",
        "objective","deadline","schedule","reschedule","request","client","kickoff","closing",
        "planning","feedback","quarterly","annual","all-hands","presentation","wrap-up",
        "resolutions","voting","stakeholders","whiteboard","task","group","Q1","Q2","Q3","Q4",
        "minutes of meeting","agenda topics"
    }
    sports_keywords = {
        "soccer","football","goal","basketball","baseball","tennis","cricket","volleyball","hockey","golf","rugby",
        "boxing","mma","knockout","referee","linesman","athlete","team","score","tournament","league","championship",
        "fifa","uefa","nba","nfl","nhl","mlb","olympics","medal","track","marathon","running","sprint","coach",
        "warm-up","game","match","season","draft","playoff","cup","stadium","arena","fans","spectators",
        "penalty","foul","corner","free","kick","serve","ace","bat","pitch","player","lineup","victory","win","loss",
        "draw","scoreboard","halftime"
    }
    stock_market_keywords = {
        "stock","stocks","shares","market","nasdaq","nyse","exchange","ipo","bull","bear","bullish",
        "bearish","dividend","investment","investor","price","trading","broker","portfolio","etf","mutual","fund",
        "index","dow","jones","futures","options","margin","short","selling","long","position","ticker","symbol",
        "capital","gains","losses","volatility","analysis","technical","fundamental","earnings","quarterly","report",
        "balance","sheet","revenue","profit","loss","wall","street","bond","yield","interest","rate","federal",
        "reserve","blue","chip","penny","limit","order","stop","volume","market","cap","pipeline","shareholder",
        "diversification","hedge","candlestick","day","swing"
    }
    politics_keywords = {
        "minister","parliament","government","president","senate","congress","bill","law","policy","election",
        "campaign","vote","voting","party","democrat","republican","conservative","liberal","debate","governor",
        "mayor","politician","candidate","referendum","constitution","legislation","diplomacy","treaty","ambassador",
        "coalition","cabinet","state","department","white","house","prime","chancellor","opposition","motion",
        "majority","minority","judiciary","court","supreme","justice","senator","representative",
        "house of lords","house of commons","congressional","hearing","impeachment","protest","movement",
        "finance","lobbying","foreign","policy","veto","executive","order","administration","left-wing",
        "right-wing","voter","tax","public","office","officeholder","republic","senatorial"
    }

    label_sets = [
        ("educational_training", educational_training_keywords),
        ("tutorials", tutorials_keywords),
        ("meetings", meetings_keywords),
        ("sports", sports_keywords),
        ("stock_market", stock_market_keywords),
        ("politics", politics_keywords)
    ]

    main_words_set = set(main_words)
    for label_name, keywords in label_sets:
        if keywords.intersection(main_words_set):
            return label_name
    return "others"

def get_user_label(default_label):
    user_label = input(f"Enter a label manually (or press Enter to use '{default_label}'): ").strip()
    return user_label if user_label else default_label

def main():
    client = MongoClient("mongodb://localhost:27017/")
    db = client["transcript"]

    fs_processed = gridfs.GridFS(db, collection="processed_audio")
    transcripts_col = db["transcripts"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model("base", device=device)
    print(f"Loaded Whisper base model on {device}.")

    files_cursor = fs_processed.find({})
    file_count = db["processed_audio.files"].count_documents({})
    print(f"Number of processed audio files found: {file_count}")

    if file_count == 0:
        print("No processed audio files to transcribe. Exiting.")
        return

    for grid_out in files_cursor:
        file_id = grid_out._id
        filename = grid_out.filename
        print(f"\nProcessing: {filename} (ID: {file_id})")

        existing_doc = transcripts_col.find_one({"processed_audio_file_id": file_id})
        if existing_doc:
            print("Transcript already exists. Skipping...")
            continue

        file_data = fs_processed.get(file_id)
        audio_bytes = file_data.read()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            tmp_file_name = tmp_file.name
            tmp_file.write(audio_bytes)

        try:
            result = model.transcribe(tmp_file_name)
            transcript_text = result["text"]
            print("  Transcription complete.")
        except Exception as e:
            print(f"  ERROR transcribing {filename}: {e}")
            os.remove(tmp_file_name)
            continue

        main_words = extract_main_words(transcript_text)
        print(f"  Main words (top 100): {main_words}")

        auto_label = auto_assign_label(main_words)
        final_label = get_user_label(auto_label)
        print(f"  Final assigned label: {final_label}")

        transcripts_col.insert_one({
            "processed_audio_file_id": file_id,
            "audio_filename": filename,
            "transcript": transcript_text,
            "main_words": main_words,
            "label": final_label
        })
        print("  Transcript stored in `transcripts` collection.")

        os.remove(tmp_file_name)

    print("\nAll processed audio files have been transcribed and labeled.")

if __name__ == "__main__":
    main()
