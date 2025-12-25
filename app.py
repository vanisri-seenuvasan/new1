import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone as PineconeClient, ServerlessSpec
import logging
import threading
import time
import re
import json
from datetime import datetime
import uuid
import mysql.connector

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress noisy logs
logging.getLogger("pinecone_plugin_interface").setLevel(logging.WARNING)

# Load environment variables
load_dotenv()
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")

# Initialize Flask app
app = Flask(__name__)
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="Vanisri@2004",
        database="studybot"
    )

# Global variables
rag_chain = None
retriever = None
app_initialized = False
init_lock = threading.Lock()

# Session tracking
user_sessions = {}  # Store session info: {session_id: {filename, upload_time, file_path}}
current_session_id = None
current_document_name = None

# System prompt for the AI with strict current document requirement
system_prompt = (
    "You are a helpful assistant for question-answering tasks about academic materials. "
    "Use ONLY the following pieces of retrieved context from the CURRENTLY UPLOADED document to answer the question. "
    "Do NOT use information from any other documents, previous uploads, or general knowledge. "
    "If the answer cannot be found in the provided context, say: 'I cannot find this information in the current document.' "
    "Provide accurate, concise information in a professional manner. "
    "At the end of your response, include citations mentioning ONLY the source documents that are actually relevant to your answer. "
    "Format citations as: [Source: filename.pdf, page X]"
    "\n\n"
    "{context}"
)

# Quiz generation prompt (current document only)
quiz_prompt = (
    "You are an educational assistant tasked with creating quizzes based on the CURRENTLY UPLOADED academic material. "
    "Based ONLY on the following context from the CURRENT document, create a quiz with {num_questions} questions. "
    "Do NOT use information from any other documents or general knowledge. "
    "For each question, provide:\n"
    "1. The question text\n"
    "2. Four multiple-choice options (A, B, C, D)\n"
    "3. The correct answer (just the letter)\n"
    "4. A brief explanation of why that answer is correct\n\n"
    "Format the quiz as a JSON object with this structure:\n"
    "{{\n"
    "  \"title\": \"Quiz Title\",\n"
    "  \"description\": \"Brief description of quiz content\",\n"
    "  \"questions\": [\n"
    "    {{\n"
    "      \"id\": 1,\n"
    "      \"question\": \"Question text here\",\n"
    "      \"options\": {{\"A\": \"Option A\", \"B\": \"Option B\", \"C\": \"Option C\", \"D\": \"Option D\"}},\n"
    "      \"correct_answer\": \"A\",\n"
    "      \"explanation\": \"Explanation of correct answer\"\n"
    "    }}\n"
    "  ]\n"
    "}}\n\n"
    "Context:\n{context}"
)

# Summarization prompt (current document only)
summary_prompt = (
    "You are an expert at summarizing academic documents. "
    "Based ONLY on the following context from the CURRENTLY UPLOADED document, create a comprehensive summary that includes:\n"
    "1. Main topics and themes covered\n"
    "2. Key concepts and definitions\n"
    "3. Important facts, figures, or dates\n"
    "4. Practical applications or examples mentioned\n"
    "5. Any conclusions or recommendations\n\n"
    "Do NOT include information from any other documents or general knowledge. "
    "Format the summary in a clear, organized manner with sections and bullet points where appropriate.\n"
    "Keep the summary concise but thorough (approximately 500-800 words).\n\n"
    "Context:\n{context}"
)

def get_embeddings():
    """Get embeddings model with multiple fallback options"""
    try:
        # Try the new langchain-huggingface package
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            logger.info("Using langchain_huggingface.HuggingFaceEmbeddings")
            return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        except ImportError:
            pass
        
        # Try the deprecated import
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings
            logger.info("Using langchain_community.embeddings.HuggingFaceEmbeddings")
            return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        except ImportError:
            logger.warning("Could not import HuggingFaceEmbeddings")
            return None
            
    except Exception as e:
        logger.error(f"Error getting embeddings: {str(e)}")
        return None

def get_documents_by_source(source_filter=None):
    """Retrieve documents filtered by source"""
    try:
        embeddings = get_embeddings()
        if embeddings is None:
            return []
        
        from langchain_pinecone import Pinecone
        
        # Get vector store
        docsearch = Pinecone.from_existing_index(
            index_name="campus1-materials",
            embedding=embeddings
        )
        
        # Set up filter
        filter_dict = {}
        if source_filter:
            filter_dict = {"source": source_filter}
        
        # Retrieve documents with filter
        retriever = docsearch.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 20,
                "filter": filter_dict
            }
        )
        
        # Get documents for the specific source
        docs = retriever.invoke("summary overview content key points")
        
        return docs if docs else []
    except Exception as e:
        logger.error(f"Error retrieving documents: {str(e)}")
        return []

def generate_summary(source_filter=None):
    """Generate a comprehensive summary of specific document"""
    try:
        if not source_filter:
            return "No document specified for summarization."
        
        docs = get_documents_by_source(source_filter)
        if not docs:
            return f"No content available from '{source_filter}' for summarization."
        
        # Combine context from documents
        context = "\n\n".join([
            f"Source: {doc.metadata.get('source', 'unknown')}, Page: {doc.metadata.get('page', 'unknown')}\nContent: {doc.page_content}"
            for doc in docs
        ])
        
        # Initialize LLM
        from langchain_community.llms import Ollama
        llm = Ollama(model="gemma:2b", temperature=0.2)
        
        # Create prompt template
        from langchain_core.prompts import ChatPromptTemplate
        prompt = ChatPromptTemplate.from_messages([
            ("system", summary_prompt),
            ("human", "{input}")
        ])
        
        # Format the prompt
        formatted_prompt = prompt.format(context=context, input="Generate a comprehensive summary")
        
        # Get response from LLM
        response = llm.invoke(formatted_prompt)
        
        return response
    except Exception as e:
        logger.error(f"Error generating summary: {str(e)}")
        return f"Error generating summary: {str(e)}"

def generate_quiz(num_questions=5, source_filter=None):
    """Generate a quiz based on specific document content"""
    try:
        if not source_filter:
            return None
        
        docs = get_documents_by_source(source_filter)
        if not docs:
            return None
        
        # Combine context from documents
        context = "\n\n".join([
            f"Source: {doc.metadata.get('source', 'unknown')}, Page: {doc.metadata.get('page', 'unknown')}\nContent: {doc.page_content}"
            for doc in docs
        ])
        
        # Initialize LLM
        from langchain_community.llms import Ollama
        llm = Ollama(model="gemma:2b", temperature=0.4)
        
        # Create prompt template
        from langchain_core.prompts import ChatPromptTemplate
        prompt = ChatPromptTemplate.from_messages([
            ("system", quiz_prompt),
            ("human", "{input}")
        ])
        
        # Format the prompt
        formatted_prompt = prompt.format(
            context=context, 
            num_questions=num_questions,
            input="Generate a quiz based on the current study materials"
        )
        
        # Get response from LLM
        response = llm.invoke(formatted_prompt)
        
        # Try to parse JSON from response
        try:
            # Extract JSON from response if it contains other text
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                quiz_json = json.loads(json_match.group())
                return quiz_json
            else:
                # If no JSON found, create a structured quiz from the text
                return {
                    "title": f"Quiz from {source_filter}",
                    "description": f"Quiz generated from {source_filter}",
                    "questions": parse_quiz_from_text(response)
                }
        except json.JSONDecodeError:
            # If JSON parsing fails, return the raw response
            return {
                "title": f"Quiz from {source_filter}",
                "description": f"Quiz generated from {source_filter}",
                "raw_response": response
            }
    except Exception as e:
        logger.error(f"Error generating quiz: {str(e)}")
        return None

def parse_quiz_from_text(text):
    """Parse quiz questions from text response"""
    questions = []
    question_blocks = re.split(r'\n\d+\.|\nQuestion\s*\d+:', text)
    
    for i, block in enumerate(question_blocks[1:6], 1):  # Limit to 5 questions
        lines = [line.strip() for line in block.strip().split('\n') if line.strip()]
        if len(lines) >= 6:
            question_text = lines[0]
            options = {}
            correct_answer = None
            explanation = ""
            
            for line in lines[1:]:
                if re.match(r'^[A-D]\.', line):
                    option_match = re.match(r'^([A-D])\.\s*(.*)$', line)
                    if option_match:
                        options[option_match.group(1)] = option_match.group(2)
                elif re.match(r'^Correct.*[A-D]', line, re.IGNORECASE):
                    match = re.search(r'([A-D])', line)
                    if match:
                        correct_answer = match.group(1)
                elif 'explanation' in line.lower() or 'because' in line.lower():
                    explanation = line
            
            if question_text and len(options) == 4 and correct_answer:
                questions.append({
                    "id": i,
                    "question": question_text,
                    "options": options,
                    "correct_answer": correct_answer,
                    "explanation": explanation if explanation else "No explanation provided"
                })
    
    return questions if questions else [{"id": 1, "question": "Could not parse quiz questions from response", "options": {"A": "Option A", "B": "Option B", "C": "Option C", "D": "Option D"}, "correct_answer": "A", "explanation": "Please try again or check the uploaded documents."}]

def initialize_pinecone_index():
    """Initialize Pinecone index if it doesn't exist"""
    try:
        pc = PineconeClient(api_key=PINECONE_API_KEY)
        index_name = "campus1-materials"
        
        # Check if index exists, create if not
        if index_name not in pc.list_indexes().names():
            logger.info(f"Creating Pinecone index: {index_name}")
            pc.create_index(
                name=index_name,
                dimension=384,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
            time.sleep(10)
            return True, pc
        logger.info(f"Pinecone index {index_name} already exists")
        return False, pc
    except Exception as e:
        logger.error(f"Error initializing Pinecone: {str(e)}")
        return False, None

def load_and_process_pdfs(pc):
    """Load and process initial PDF documents (only called during first initialization)"""
    pdf_folder = "research/Data/"
    all_documents = []
    
    if not os.path.exists(pdf_folder):
        logger.info(f"Initial PDF folder not found: {pdf_folder}, skipping initial load")
        return False
    
    for file_name in os.listdir(pdf_folder):
        if file_name.endswith(".pdf"):
            pdf_path = os.path.join(pdf_folder, file_name)
            logger.info(f"Loading initial PDF: {pdf_path}")
            try:
                loader = PyPDFLoader(pdf_path)
                docs = loader.load()
                
                for doc in docs:
                    doc.metadata["source"] = file_name
                    if "page" not in doc.metadata:
                        doc.metadata["page"] = "unknown"
                    doc.metadata["initial_load"] = True
                    doc.metadata["upload_time"] = datetime.now().isoformat()
                
                all_documents.extend(docs)
                logger.info(f"Loaded {len(docs)} pages from {file_name}")
            except Exception as e:
                logger.error(f"Error loading {pdf_path}: {str(e)}")
    
    if not all_documents:
        logger.info("No initial documents were loaded")
        return False
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=400,
        separators=["\n\n", "\n", " ", ""],
        length_function=len
    )
    text_chunks = splitter.split_documents(all_documents)
    logger.info(f"Split into {len(text_chunks)} text chunks")
    
    embeddings = get_embeddings()
    if embeddings is None:
        logger.error("No embedding method available.")
        return False
    
    logger.info("Uploading initial documents to Pinecone...")
    try:
        from langchain_pinecone import Pinecone
        
        batch_size = 50
        for i in range(0, len(text_chunks), batch_size):
            batch = text_chunks[i:i+batch_size]
            batch_num = i//batch_size + 1
            total_batches = (len(text_chunks)-1)//batch_size + 1
            logger.info(f"Processing batch {batch_num}/{total_batches}")
            
            Pinecone.from_documents(
                documents=batch,
                embedding=embeddings,
                index_name="campus1-materials"
            )
            
            time.sleep(2)
            
        logger.info("Initial documents uploaded to Pinecone successfully")
        return True
    except Exception as e:
        logger.error(f"Error uploading to Pinecone: {str(e)}")
        return False

def expand_query(query):
    """Add related terms to improve retrieval"""
    query_expansions = {
        "campus": "university college school institution education academic",
        "smart": "intelligent digital technology iot connected automated",
        "facility": "building infrastructure resource amenity equipment",
        "department": "division faculty school program administration",
        "course": "class subject curriculum lecture seminar tutorial",
        "student": "undergraduate graduate pupil learner scholar",
        "faculty": "professor instructor teacher academic staff",
        "library": "books resources study research reference",
        "lab": "laboratory experiment research science technology",
        "technology": "tech digital computer software hardware",
        "sustainability": "green eco-friendly environment energy conservation",
        "iot": "internet of things sensors devices connected smart",
        "transportation": "transit shuttle bus parking mobility",
        "security": "safety protection surveillance access control",
        "admission": "enrollment application acceptance requirements",
        "tuition": "fees cost payment financial aid scholarship",
        "housing": "dormitory residence hall accommodation living",
        "event": "activity program conference seminar workshop",
        "research": "study investigation experiment analysis project"
    }
    
    expanded = query.lower()
    for term, expansion in query_expansions.items():
        if term in expanded:
            expanded += " " + expansion
    
    return expanded

def setup_rag_chain():
    """Set up the RAG chain for question answering"""
    try:
        embeddings = get_embeddings()
        if embeddings is None:
            logger.error("No embeddings available.")
            return None, None
        
        from langchain_pinecone import Pinecone
        
        docsearch = Pinecone.from_existing_index(
            index_name="campus1-materials",
            embedding=embeddings
        )
        
        retriever = docsearch.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 3,
                "filter": {}  # Will be populated dynamically based on current document
            }
        )
        
        from langchain_community.llms import Ollama
        llm = Ollama(model="gemma:2b", temperature=0.3)
        
        from langchain_core.prompts import ChatPromptTemplate
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}")
        ])
        
        def simple_rag_chain(query_dict):
            question = query_dict["input"]
            current_source = query_dict.get("current_source", None)
            
            # Set filter based on current document
            filter_dict = {}
            if current_source:
                filter_dict = {"source": current_source}
            else:
                # If no current source, return error
                return {
                    "answer": "Please upload a document first before asking questions.",
                    "context": [],
                    "source": None
                }
            
            # Update retriever filter
            retriever.search_kwargs["filter"] = filter_dict
            
            # Get relevant documents
            docs = retriever.invoke(question)
            
            if not docs:
                return {
                    "answer": f"I cannot find relevant information about this in '{current_source}'. Please ask about content from the uploaded document.",
                    "context": [],
                    "source": current_source
                }
            
            # Combine context
            context = "\n\n".join([
                f"Source: {doc.metadata.get('source', 'unknown')}, Page: {doc.metadata.get('page', 'unknown')}\nContent: {doc.page_content}"
                for doc in docs
            ])
            
            formatted_prompt = prompt.format(context=context, input=question)
            response = llm.invoke(formatted_prompt)
            
            return {
                "answer": response,
                "context": docs,
                "source": current_source
            }
        
        return simple_rag_chain, retriever
    except Exception as e:
        logger.error(f"Error setting up RAG chain: {str(e)}")
        return None, None

def initialize_app():
    """Initialize the application"""
    global rag_chain, app_initialized, retriever, current_session_id, current_document_name
    
    with init_lock:
        if app_initialized:
            return
            
        logger.info("Initializing application...")
        
        index_created, pc = initialize_pinecone_index()
        
        if pc is None:
            logger.error("Failed to initialize Pinecone")
            app_initialized = True
            return
            
        if index_created:
            logger.info("Processing initial PDF documents...")
            success = load_and_process_pdfs(pc)
            if not success:
                logger.info("No initial documents processed, will rely on user uploads")
        
        rag_chain, retriever = setup_rag_chain()
        if rag_chain is None:
            logger.error("Failed to set up RAG chain")
        else:
            logger.info("RAG chain setup completed successfully")
        
        app_initialized = True

@app.before_request
def before_request():
    """Initialize the app before the first request"""
    if not app_initialized:
        thread = threading.Thread(target=initialize_app)
        thread.daemon = True
        thread.start()

@app.route("/")
def home():
    """Render the main chat interface"""
    return render_template("chat.html")

# FIXED: Removed duplicate route definition
@app.route("/quiz")
def quiz_page():
    """Render the quiz interface"""
    return render_template("quiz.html")

@app.route("/summarize_doc")
def summarize_page():
    """Render the summarization interface"""
    return render_template("summarize.html")

@app.route("/status")
def status():
    """Check application status"""
    return jsonify({
        "initialized": app_initialized,
        "rag_chain_ready": rag_chain is not None,
        "current_document": current_document_name,
        "current_session": current_session_id
    })

@app.route("/current_document", methods=["GET"])
def get_current_document():
    """Get information about the currently active document"""
    if current_session_id and current_session_id in user_sessions:
        return jsonify({
            "filename": user_sessions[current_session_id]["filename"],
            "upload_time": user_sessions[current_session_id]["upload_time"].isoformat(),
            "session_id": current_session_id
        })
    return jsonify({"current_document": None})

@app.route("/submit_quiz", methods=["POST"])
def submit_quiz():
    try:
        data = request.get_json()

        user_id = data.get("user_id", 1)  # temporary
        score = data.get("score")
        total_marks = data.get("total_marks")
        answers = data.get("answers")  # list of answers

        db = get_db_connection()
        cursor = db.cursor()

        # 1️⃣ Insert attempt
        cursor.execute(
            "INSERT INTO quiz_attempts (user_id, score, total_marks) VALUES (%s, %s, %s)",
            (user_id, score, total_marks)
        )
        attempt_id = cursor.lastrowid

        # 2️⃣ Insert answers
        for ans in answers:
            cursor.execute(
                """
                INSERT INTO user_answers
                (attempt_id, question_id, selected_option, is_correct)
                VALUES (%s, %s, %s, %s)
                """,
                (
                    attempt_id,
                    ans["question_id"],
                    ans["selected_option"],
                    ans["is_correct"]
                )
            )

        db.commit()
        cursor.close()
        db.close()

        return jsonify({"message": "Quiz result saved successfully"})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/ask", methods=["POST"])
def ask_question():
    """Handle question asking with accurate citations from current document only"""
    if not app_initialized:
        return jsonify({"answer": "System is still initializing. Please try again in a moment."})
    
    if rag_chain is None:
        return jsonify({"answer": "RAG system not available."})
    
    try:
        data = request.get_json()
        question = data.get("question", "")
        
        if not question:
            return jsonify({"answer": "Please provide a question."})
        
        # Get current document info
        current_source = current_document_name
        
        if not current_source:
            return jsonify({
                "answer": "Please upload a document first before asking questions. I need to know which document to reference."
            })
        
        expanded_question = expand_query(question)
        logger.info(f"Querying current document: {current_source}, Question: '{question}'")
        
        response = rag_chain({
            "input": expanded_question,
            "current_source": current_source
        })
        
        answer = response["answer"]
        retrieved_docs = response.get("context", [])
        
        # Add source information if we have documents
        if retrieved_docs:
            sources = set()
            for doc in retrieved_docs:
                source = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", "unknown")
                sources.add(f"[Source: {source}, page {page}]")
            
            if sources:
                answer += f"\n\n**References from current document:**\n" + "\n".join(sorted(sources))
        else:
            answer += f"\n\n*No specific references found in '{current_source}'.*"
        
        return jsonify({
            "answer": answer,
            "current_document": current_source
        })
    except Exception as e:
        logger.error(f"Error processing question: {str(e)}")
        return jsonify({"answer": "Sorry, I encountered an error while processing your question."})

@app.route("/summarize", methods=["POST"])
def summarize():
    """Generate summary of current document only"""
    if not app_initialized:
        return jsonify({"summary": "System is still initializing. Please try again in a moment."})
    
    try:
        # Get current document
        current_source = current_document_name
        
        if not current_source:
            return jsonify({"summary": "Please upload a document first to generate a summary."})
        
        summary = generate_summary(source_filter=current_source)
        return jsonify({
            "summary": summary,
            "document": current_source
        })
    except Exception as e:
        logger.error(f"Error generating summary: {str(e)}")
        return jsonify({"summary": f"Error generating summary: {str(e)}"})

@app.route("/generate_quiz", methods=["POST"])
def generate_quiz_endpoint():
    """Generate quiz based on current document only"""
    if not app_initialized:
        return jsonify({"error": "System is still initializing. Please try again in a moment."})
    
    try:
        # Get current document
        current_source = current_document_name
        
        if not current_source:
            return jsonify({"error": "Please upload a document first to generate a quiz."})
        
        data = request.get_json()
        num_questions = data.get("num_questions", 5)
        difficulty = data.get("difficulty", "mixed")  # Get difficulty if provided
        
        quiz = generate_quiz(num_questions, source_filter=current_source)
        if quiz:
            quiz["document"] = current_source
            
            # Ensure questions have proper IDs
            if "questions" in quiz:
                for i, question in enumerate(quiz["questions"]):
                    question["id"] = i + 1
            
            return jsonify(quiz)
        else:
            return jsonify({"error": f"Failed to generate quiz from '{current_source}'. No relevant content found."})
    except Exception as e:
        logger.error(f"Error generating quiz: {str(e)}")
        return jsonify({"error": f"Error generating quiz: {str(e)}"})
    

def get_feedback(percentage):
    """Get feedback based on score percentage"""
    if percentage >= 90:
        return "🎉 Outstanding! You've mastered this material perfectly!"
    elif percentage >= 75:
        return "👍 Excellent work! You have a strong understanding of the material."
    elif percentage >= 60:
        return "📚 Good effort! Review the explanations to improve your understanding."
    else:
        return "💪 Keep studying! Review the materials and try again."

# REMOVED: This duplicate route definition causes the error
# @app.route("/quiz", methods=["GET"])
# def quiz_page():
#     """Render the quiz interface"""
#     return render_template("quiz.html")

@app.route("/upload", methods=["POST"])
def upload_pdf():
    """Handle PDF uploads - sets this as the current document"""
    global current_session_id, current_document_name
    
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        if file and file.filename.endswith('.pdf'):
            upload_folder = "uploads"
            os.makedirs(upload_folder, exist_ok=True)
            file_path = os.path.join(upload_folder, file.filename)
            file.save(file_path)
            
            # Create a new session for this upload
            session_id = str(uuid.uuid4())
            current_session_id = session_id
            current_document_name = file.filename
            
            user_sessions[session_id] = {
                "filename": file.filename,
                "upload_time": datetime.now(),
                "file_path": file_path
            }
            
            # Process the document
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            
            for doc in docs:
                doc.metadata["source"] = file.filename
                if "page" not in doc.metadata:
                    doc.metadata["page"] = "unknown"
                doc.metadata["session_id"] = session_id
                doc.metadata["upload_time"] = datetime.now().isoformat()
                doc.metadata["current_document"] = True
            
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=400,
                separators=["\n\n", "\n", " ", ""],
                length_function=len
            )
            text_chunks = splitter.split_documents(docs)
            
            embeddings = get_embeddings()
            if embeddings is None:
                return jsonify({"error": "Embeddings not available."}), 500
            
            from langchain_pinecone import Pinecone
            
            batch_size = 50
            for i in range(0, len(text_chunks), batch_size):
                batch = text_chunks[i:i+batch_size]
                Pinecone.from_documents(
                    documents=batch,
                    embedding=embeddings,
                    index_name="campus1-materials"
                )
                time.sleep(1)
            
            logger.info(f"Document '{file.filename}' uploaded and set as current document")
            
            return jsonify({
                "message": f"PDF '{file.filename}' uploaded and processed successfully",
                "filename": file.filename,
                "session_id": session_id,
                "current_document": True
            })
        else:
            return jsonify({"error": "Invalid file type. Please upload a PDF."}), 400
    except Exception as e:
        logger.error(f"Error uploading PDF: {str(e)}")
        return jsonify({"error": "Failed to process PDF"}), 500

@app.route("/clear_session", methods=["POST"])
def clear_session():
    """Clear the current session/document"""
    global current_session_id, current_document_name
    
    old_document = current_document_name
    current_session_id = None
    current_document_name = None
    
    logger.info(f"Cleared current session. Document was: {old_document}")
    
    return jsonify({
        "message": f"Session cleared. Document '{old_document}' is no longer active.",
        "cleared_document": old_document
    })

@app.route("/list_documents", methods=["GET"])
def list_documents():
    """List all uploaded documents"""
    try:
        embeddings = get_embeddings()
        if embeddings is None:
            return jsonify({"documents": []})
        
        from langchain_pinecone import Pinecone
        
        docsearch = Pinecone.from_existing_index(
            index_name="campus1-materials",
            embedding=embeddings
        )
        
        # Get unique sources from metadata (this is a simplified approach)
        # In production, you might want to maintain a separate document registry
        retriever = docsearch.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 100}  # Get many docs to find unique sources
        )
        
        docs = retriever.invoke("")
        sources = set()
        
        for doc in docs:
            source = doc.metadata.get("source")
            if source:
                sources.add(source)
        
        return jsonify({
            "documents": list(sources),
            "current_document": current_document_name
        })
    except Exception as e:
        logger.error(f"Error listing documents: {str(e)}")
        return jsonify({"documents": []})
    


@app.route("/switch_document", methods=["POST"])
def switch_document():
    """Switch to a different document"""
    global current_document_name
    
    try:
        data = request.get_json()
        document_name = data.get("document_name")
        
        if not document_name:
            return jsonify({"error": "No document name provided"}), 400
        
        # Check if document exists in Pinecone
        embeddings = get_embeddings()
        if embeddings is None:
            return jsonify({"error": "Embeddings not available"}), 500
        
        from langchain_pinecone import Pinecone
        
        docsearch = Pinecone.from_existing_index(
            index_name="campus1-materials",
            embedding=embeddings
        )
        
        # Try to retrieve at least one chunk from this document
        retriever = docsearch.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 1,
                "filter": {"source": document_name}
            }
        )
        
        docs = retriever.invoke("")
        
        if not docs:
            return jsonify({"error": f"Document '{document_name}' not found in database"}), 404
        
        # Set as current document
        current_document_name = document_name
        
        # Find or create session for this document
        session_id = None
        for sid, session_info in user_sessions.items():
            if session_info["filename"] == document_name:
                session_id = sid
                break
        
        if not session_id:
            session_id = str(uuid.uuid4())
            user_sessions[session_id] = {
                "filename": document_name,
                "upload_time": datetime.now(),
                "file_path": f"Previously uploaded: {document_name}"
            }
        
        return jsonify({
            "message": f"Switched to document: {document_name}",
            "document": document_name,
            "session_id": session_id
        })
    except Exception as e:
        logger.error(f"Error switching document: {str(e)}")
        return jsonify({"error": f"Error switching document: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)