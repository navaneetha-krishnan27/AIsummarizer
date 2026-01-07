import os
import io
import re
import json
import time
from collections import Counter
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, Response, jsonify, send_file, make_response
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import PyPDF2
from docx import Document 
import matplotlib
matplotlib.use('Agg')
from fpdf import FPDF
import spacy
from deep_translator import GoogleTranslator

# ML Imports
from sentence_transformers import SentenceTransformer, util

# Sumy Imports
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer 
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.utils import get_stop_words

# Load Spacy Model
try:
    nlp = spacy.load("en_core_web_sm")
except:
    import sys
    print("Spacy model not found. Run: python -m spacy download en_core_web_sm")
    sys.exit(1)

# Load ML Model
ml_model = SentenceTransformer('all-MiniLM-L6-v2')

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secure-key-123'
app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+pymysql://root:shree-krishna@localhost/nlp_summarizer'
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize DB and Login Manager
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# --- Models ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    dob = db.Column(db.String(20), nullable=False)

class Summary(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(150))
    original_text = db.Column(db.Text)
    summary_text = db.Column(db.Text)
    language = db.Column(db.String(10), default='en')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)

class ChatMessage(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    summary_id = db.Column(db.Integer, db.ForeignKey('summary.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    message = db.Column(db.Text, nullable=False)
    sender = db.Column(db.String(10), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- Utility Functions ---
def clean_text(text):
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    text = re.sub(r'UNIT\s*I{1,3}\s+', lambda m: f"UNIT {['I','II','III'].index(m.group(0).strip().split()[1])+1} ", text, flags=re.IGNORECASE)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_text(filepath):
    ext = filepath.split('.')[-1].lower()
    text = ""
    try:
        if ext == 'pdf':
            with open(filepath, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text() or ''
                    lines = page_text.split('\n')
                    if len(lines) > 5: text += '\n'.join(lines[2:-2]) + '\n'
                    else: text += '\n'.join(lines) + '\n'
        elif ext == 'docx':
            doc = Document(filepath)
            for para in doc.paragraphs: text += para.text + '\n'
        elif ext == 'txt':
            with open(filepath, 'r', encoding='utf-8') as f: text = f.read()
    except Exception:
        return ""
    return clean_text(text)

def segment_text_by_units(text):
    pattern = r'(UNIT\s*\d+|CHAPTER\s*\d+)'
    parts = re.split(pattern, text, flags=re.IGNORECASE)
    segments = {}
    current_unit = "General Overview"
    if len(parts) < 2: return {current_unit: text}
    for part in parts:
        part = part.strip()
        if not part: continue
        if re.match(pattern, part, flags=re.IGNORECASE):
            current_unit = part.upper()
            segments[current_unit] = ""
        else:
            segments[current_unit] += ' ' + part
    return segments

def ml_refine_sentences(sentences, full_text):
    try:
        texts = [str(s).strip() for s in sentences]
        doc_emb = ml_model.encode(full_text, convert_to_tensor=True)
        sent_emb = ml_model.encode(texts, convert_to_tensor=True)
        scores = util.cos_sim(sent_emb, doc_emb).squeeze()
        ranked = sorted(zip(texts, scores), key=lambda x: x[1], reverse=True)
        refined = [text for text,_ in ranked if len(text.split())>=10 and any(tok.pos_=='VERB' for tok in nlp(text))]
        return refined
    except:
        return [str(s).strip() for s in sentences]

def generate_summary_block(text, style='paragraph', sentence_count=5):
    if len(text.split())<30: return text
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = LexRankSummarizer() if style=='bullets' else LsaSummarizer()
    summarizer.stop_words = get_stop_words("english")
    try:
        sentences = summarizer(parser.document, sentence_count*2)
        final_sentences = ml_refine_sentences(sentences, text)[:sentence_count]
        return final_sentences if style=='bullets' else ' '.join(final_sentences)
    except:
        return text

def translate_summary_dict(summary_dict, target_lang):
    if target_lang=='en': return summary_dict
    translated = {}
    translator = GoogleTranslator(source='auto', target=target_lang)
    for k,v in summary_dict.items():
        try:
            t_title = translator.translate(k)
            if isinstance(v,list): t_content = [translator.translate(p) for p in v]
            else: t_content = translator.translate(v)
            translated[t_title] = t_content
        except:
            translated[k] = v
        time.sleep(0.5)
    return translated

def sanitize_for_pdf(text):
    return text.encode('latin-1', 'replace').decode('latin-1')

def analyze_document_light(text):
    doc = nlp(text[:50000]) 
    keywords = [chunk.text.lower() for chunk in doc.noun_chunks if len(chunk.text.split()) < 3]
    top_keywords = [item[0] for item in Counter(keywords).most_common(5)]
    return {'word_count': len(text.split()), 'keywords': top_keywords}

# --- Routes ---
@app.route('/')
def home(): return redirect(url_for('login'))

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method=='POST':
        login_id = request.form.get('login_id')
        password = request.form.get('password')
        user = User.query.filter((User.username==login_id)|(User.email==login_id)).first()
        if user and check_password_hash(user.password,password):
            login_user(user)
            return redirect(url_for('dashboard'))
        flash('Invalid Username/Email or Password')
    return render_template('login.html')

@app.route('/signup', methods=['GET','POST'])
def signup():
    if request.method=='POST':
        username = request.form.get('username')
        email = request.form.get('email')
        dob = request.form.get('dob')
        password = request.form.get('password')
        if len(password)<8:
            flash('Password should contain at least 8 characters')
            return redirect(url_for('signup'))
        if User.query.filter_by(email=email).first() or User.query.filter_by(username=username).first():
            flash('Email or username already exists')
            return redirect(url_for('signup'))
        hashed_pw = generate_password_hash(password, method='pbkdf2:sha256')
        db.session.add(User(username=username,email=email,dob=dob,password=hashed_pw))
        db.session.commit()
        flash('Account created successfully!')
        return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form.get('email')
        dob = request.form.get('dob')
        new_password = request.form.get('new_password')
        
        if len(new_password) < 8:
            flash('New password should contain at least 8 characters')
            return redirect(url_for('forgot_password'))

        user = User.query.filter_by(email=email, dob=dob).first()
        if user:
            user.password = generate_password_hash(new_password, method='pbkdf2:sha256')
            db.session.commit()
            flash('Password reset successfully! Please login.')
            return redirect(url_for('login'))
        else:
            flash('Verification failed! Incorrect Email or Date of Birth.')
    return render_template('forgot_password.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/profile')
@login_required
def profile():
    return render_template('user_profile.html')

@app.route('/dashboard', methods=['GET', 'POST'])
@login_required
def dashboard():
    if request.method == 'POST':
        file = request.files['file']
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            text = extract_text(filepath)
            analysis = analyze_document_light(text)
            unit_segments = segment_text_by_units(text)
            
            style = request.form.get('style') 
            length_opt = request.form.get('length') 
            language = request.form.get('language')
            
            total_target = 60 
            if length_opt == 'short': total_target = 20
            elif length_opt == 'long': total_target = 120
            
            num_units = max(1, len(unit_segments))
            sentences_per_unit = max(4, int(total_target / num_units))
            
            summary_dict = {}
            for title, content in unit_segments.items():
                summary = generate_summary_block(content, style, sentences_per_unit)
                if summary: summary_dict[title] = summary
            
            if language and language != 'en':
                summary_dict = translate_summary_dict(summary_dict, language)
                
            new_sum = Summary(
                filename=filename, 
                original_text=text, 
                summary_text=json.dumps(summary_dict),
                language=language, 
                user_id=current_user.id
            )
            db.session.add(new_sum)
            db.session.commit()
            
            return render_template('result.html', summary_dict=summary_dict, analysis=analysis, filename=filename, summary_id=new_sum.id, language=language, original=text, chat_history=[])
                                   
    return render_template('dashboard.html')

@app.route('/download_pdf/<int:id>')
@login_required
def download_pdf(id):
    summary = Summary.query.get_or_404(id)
    if summary.language and summary.language != 'en':
        flash("PDF Download is restricted to English. Please use Word Download for translations.")
        return redirect(url_for('view_summary', id=id))
    summary_data = json.loads(summary.summary_text)
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, txt=f"Summary: {sanitize_for_pdf(summary.filename)}", ln=True, align='C')
    pdf.ln(10)
    for title in sorted(summary_data.keys()):
        pdf.set_font("Arial", 'B', 14)
        pdf.cell(0, 10, txt=sanitize_for_pdf(title), ln=True)
        pdf.set_font("Arial", size=12)
        content = summary_data[title]
        if isinstance(content, list): 
            for point in content:
                clean_point = sanitize_for_pdf(point)
                pdf.cell(10, 6, txt="-", align='R')
                pdf.multi_cell(0, 6, txt=clean_point)
                pdf.ln(2)
        else:
            clean_content = sanitize_for_pdf(str(content))
            pdf.multi_cell(0, 6, txt=clean_content)
        pdf.ln(5)
    response = make_response(pdf.output(dest='S').encode('latin-1'))
    response.headers['Content-Type'] = 'application/pdf'
    response.headers['Content-Disposition'] = f'attachment; filename=summary_{id}.pdf'
    return response

@app.route('/download_word/<int:id>')
@login_required
def download_word(id):
    summary = Summary.query.get_or_404(id)
    summary_data = json.loads(summary.summary_text)
    doc = Document()
    doc.add_heading(f"Summary: {summary.filename}", 0)
    for title in sorted(summary_data.keys()):
        doc.add_heading(title, level=1)
        content = summary_data[title]
        if isinstance(content, list): 
            for point in content: doc.add_paragraph(point, style='List Bullet')
        else: doc.add_paragraph(str(content))
    file_stream = io.BytesIO()
    doc.save(file_stream)
    file_stream.seek(0)
    return send_file(file_stream, as_attachment=True, download_name=f"summary_{id}.docx", mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document")

@app.route('/history')
@login_required
def history():
    summaries = Summary.query.filter_by(user_id=current_user.id).order_by(Summary.created_at.desc()).all()
    return render_template('history.html', summaries=summaries)

@app.route('/view/<int:id>')
@login_required
def view_summary(id):
    summary = Summary.query.get_or_404(id)
    analysis = analyze_document_light(summary.original_text)
    try: summary_dict = json.loads(summary.summary_text)
    except: summary_dict = {"Summary": summary.summary_text}
    chat_history = ChatMessage.query.filter_by(summary_id=id).order_by(ChatMessage.timestamp).all()
    return render_template('result.html', summary_dict=summary_dict, analysis=analysis, summary_id=summary.id, filename=summary.filename, language=summary.language, original=summary.original_text, chat_history=chat_history)

@app.route('/delete/<int:id>')
@login_required
def delete_summary(id):
    summary = Summary.query.get_or_404(id)
    if summary.user_id == current_user.id:
        ChatMessage.query.filter_by(summary_id=id).delete() 
        db.session.delete(summary)
        db.session.commit()
    return redirect(url_for('history'))

@app.route('/chat_api', methods=['POST'])
@login_required
def chat_api():
    data = request.json
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    text = data.get('context', '')
    question = data.get('question', '').strip()
    summary_id = data.get('summary_id') 
    text = re.sub(r'\s+', ' ', text)
    sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s', text)
    answer = None
    if len(question.split()) < 4:
        for sent in sentences:
            if question.lower() in sent.lower():
                answer = f"Found in text: \"{sent}\""
                break
    if not answer:
        corpus = sentences[:2000] + [question]
        try:
            vectorizer = TfidfVectorizer()
            tfidf_matrix = vectorizer.fit_transform(corpus)
            cosine_sims = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
            best_match_idx = cosine_sims.argmax()
            if cosine_sims[0, best_match_idx] > 0.1: answer = sentences[best_match_idx]
            else: answer = "I couldn't find a specific answer in the document."
        except: answer = "Error processing question."
    if summary_id:
        db.session.add(ChatMessage(summary_id=summary_id, user_id=current_user.id, message=question, sender='user'))
        db.session.add(ChatMessage(summary_id=summary_id, user_id=current_user.id, message=answer, sender='bot'))
        db.session.commit()
    return jsonify({'answer': answer})

@app.route('/clear_chat/<int:summary_id>', methods=['POST'])
@login_required
def clear_chat(summary_id):
    ChatMessage.query.filter_by(summary_id=summary_id, user_id=current_user.id).delete()
    db.session.commit()
    return jsonify({'status': 'success'})

if __name__ == '__main__':
    with app.app_context(): db.create_all()
    app.run(debug=True)