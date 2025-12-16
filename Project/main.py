import streamlit as st
from langsmith import Client
from langsmith.run_helpers import trace
from utils.sqllite_helper import save_feedback, init_db
#init_db()
import os
import re
import json
import io
import zipfile
if 'language' not in st.session_state:
    st.session_state['language'] = ""
if 'generation_result' not in st.session_state:
    st.session_state.generation_result = None
if 'selected_language' not in st.session_state:
    st.session_state['selected_language'] = ""
if 'finished' not in st.session_state:
    st.session_state.finished = False
if "feedback_tests" not in st.session_state:
            st.session_state.feedback_tests = ""
if "feedback_code" not in st.session_state:
            st.session_state.feedback_code = ""
if "feedback_architecture" not in st.session_state:
            st.session_state.feedback_architecture = ""
if "feedback_docs" not in st.session_state:
            st.session_state.feedback_docs = ""
from graph import run_all_agents
import time
from utils.logger import get_logger
import asyncio
from uuid import uuid4
from langchain_core.prompts import PromptTemplate
from utils.sessions import SessionManager
# from langchain.chains import LLMChain
from langchain_core.prompts.prompt import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()

submit_story =False
submitted_feedback = False
finished = False
d=[]
result = None
import sys
# Initialize logger
logger = get_logger(__name__)
def slugify(text: str) -> str:
    """TODO: Convert text to safe filename slug."""

    text = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower())
    return text[:50].strip("_") or "story"

def get_file_extension(language: str) -> str:
    """Get the appropriate file extension for the given programming language."""
    extension_map = {
        "java": ".java",
        "nodejs": ".js",
        ".net": ".cs",
        "python": ".py",
        "go": ".go",
        "ruby": ".rb",
        "php": ".php",
        "kotlin": ".kt"
    }
    return extension_map.get(language.lower(), ".txt")

def get_test_extension(language: str) -> str:
    """Get the appropriate test file extension for the given programming language."""
    test_extension_map = {
        "java": ".java",
        "nodejs": ".test.js",
        ".net": ".cs",
        "python": ".py",
        "go": "_test.go",
        "ruby": "_spec.rb",
        "php": "Test.php",
        "kotlin": ".kt"
    }
    return test_extension_map.get(language.lower(), ".txt")

def create_zip_archive(result: dict, language: str) -> bytes:
    """Create a ZIP archive containing all generated files with proper folder structure."""
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Add service files (controller, service, model)
        for service_name, files in result.get("service_outputs", {}).items():
            service_folder = f"services/{service_name}/"

            # Controller
            if files.get("controller"):
                controller_filename = f"{service_folder}controller/{service_name}Controller{get_file_extension(language)}"
                zip_file.writestr(controller_filename, files.get("controller", ""))

            # Service
            if files.get("service"):
                service_filename = f"{service_folder}service/{service_name}Service{get_file_extension(language)}"
                zip_file.writestr(service_filename, files.get("service", ""))

            # Model
            if files.get("model"):
                model_filename = f"{service_folder}model/{service_name}Model{get_file_extension(language)}"
                zip_file.writestr(model_filename, files.get("model", ""))

        # Add Swagger documentation
        for service_name, doc in result.get("swagger_outputs", {}).items():
            if doc.get("content"):
                swagger_filename = f"swagger/{service_name}Swagger.yaml"
                zip_file.writestr(swagger_filename, doc.get("content", ""))

        # Add unit tests
        for service_name, test in result.get("test_outputs", {}).items():
            if test.get("content"):
                test_filename = f"tests/{service_name}Test{get_test_extension(language)}"
                zip_file.writestr(test_filename, test.get("content", ""))

    zip_buffer.seek(0)
    return zip_buffer.getvalue()


def generate_directory_tree(result: dict, language: str) -> str:
    """Generate a visual directory tree showing the project structure."""
    tree_lines = []
    tree_lines.append("microservices_project/")

    # Get all services
    service_outputs = result.get("service_outputs", {})
    swagger_outputs = result.get("swagger_outputs", {})
    test_outputs = result.get("test_outputs", {})

    # Services folder
    if service_outputs:
        tree_lines.append("├── services/")
        service_names = list(service_outputs.keys())

        for idx, service_name in enumerate(service_names):
            is_last_service = (idx == len(service_names) - 1)
            service_prefix = "└──" if is_last_service else "├──"
            service_indent = "    " if is_last_service else "│   "

            tree_lines.append(f"│   {service_prefix} {service_name}/")

            files = service_outputs[service_name]

            # Controller folder
            if files.get("controller"):
                tree_lines.append(f"│   {service_indent}├── controller/")
                tree_lines.append(f"│   {service_indent}│   └── {service_name}Controller{get_file_extension(language)}")

            # Service folder
            if files.get("service"):
                tree_lines.append(f"│   {service_indent}├── service/")
                tree_lines.append(f"│   {service_indent}│   └── {service_name}Service{get_file_extension(language)}")

            # Model folder
            if files.get("model"):
                model_prefix = "└──" if not files.get("service") and not files.get("controller") else "└──"
                tree_lines.append(f"│   {service_indent}{model_prefix} model/")
                tree_lines.append(f"│   {service_indent}    └── {service_name}Model{get_file_extension(language)}")

    # Swagger folder
    if swagger_outputs:
        tree_lines.append("├── swagger/")
        swagger_names = list(swagger_outputs.keys())

        for idx, service_name in enumerate(swagger_names):
            is_last = (idx == len(swagger_names) - 1)
            prefix = "└──" if is_last else "├──"
            tree_lines.append(f"│   {prefix} {service_name}Swagger.yaml")

    # Tests folder
    if test_outputs:
        tree_lines.append("└── tests/")
        test_names = list(test_outputs.keys())

        for idx, service_name in enumerate(test_names):
            is_last = (idx == len(test_names) - 1)
            prefix = "└──" if is_last else "├──"
            tree_lines.append(f"    {prefix} {service_name}Test{get_test_extension(language)}")

    return "\n".join(tree_lines)

# def run_agents_thread(session_id, user_story, language, callback):
#     result = run_all_agents(user_story, language,callback)
#     session_manager.update_state(session_id, "generation_result", result)
def run_agents_thread(session_id, user_story, language):
    """
    Thread-safe execution of all agents using progress_callback.
    """
    logger.info(f"[THREAD] Working on session ID: {session_id}")

    def progress_callback(progress, message):
        # Thread-safe: store progress only, no UI calls
        session_manager.update_progress(session_id, progress, message)

    try:
        # Initial update
        session_manager.update_progress(session_id, 5, "Initializing...")

        # Run the entire agent pipeline
        result = run_all_agents(
            user_story=user_story,
            language=language,
            progress_callback=progress_callback
        )

        session_manager.update_progress(session_id, 100, "Complete - All files generated successfully")
        session_manager.update_state(session_id, "result", result)

    except Exception as e:
        session_manager.update_progress(session_id, 0, f"Error: {str(e)}")
        session_manager.update_state(session_id, "error", str(e))
        raise


logger.info("Starting CodeCrafter AI application")
st.set_page_config(
    page_title="GenAI Microservice Code Generator",
    layout="wide",
    page_icon="🚀"
)
st.title("🚀 CodeCrafter AI: GenAI-Powered Microservice Builder")
st.markdown("*Transform your ideas into production-ready microservices with AI*")
st.divider()
logger.debug("Streamlit UI initialized")


options=[]

prompting = ["Yes, I would like revised an user story", "No, I will use my user story."]

with st.form("input_form"):
    user_story = st.text_area("Enter User Story:", height=150, placeholder = "e.g. Users should register, login, subscribe...")

    # Language options with logos/emojis
    language_options = [
        "☕ Java",
        "🟢 NodeJS",
        "🔷 .NET",
        "🐍 Python",
        "🔵 Go",
        "💎 Ruby",
        "🐘 PHP",
        "🅺 Kotlin"
    ]

    language_display = st.selectbox("Choose Backend Language", language_options)

    # Extract the actual language name (remove emoji and space)
    language_map = {
        "☕ Java": "Java",
        "🟢 NodeJS": "NodeJS",
        "🔷 .NET": ".NET",
        "🐍 Python": "Python",
        "🔵 Go": "Go",
        "💎 Ruby": "Ruby",
        "🐘 PHP": "PHP",
        "🅺 Kotlin": "Kotlin"
    }
    language = language_map[language_display]

    prompting = st.radio("Would you like to revise your prompt?",prompting)
    submit = st.form_submit_button("🎯 Generate Microservices", use_container_width=True, type="primary")


if submit and user_story.strip():
    
    logger.info(f"User submitted story for language: {language}")
    logger.debug(f"User story: {user_story[:100]}...")  # Log first 100 chars

    #Revising and Advancing the User Story Prompt
    if prompting == "Yes, I would like revised an user story":
        logger.info("Generating more prompts")

        # Show progress for prompt refinement
        with st.spinner("Generating refined user story variations..."):
            original_prompt = user_story
            refiner_template = f'''
            You are an expert in prompt engineering. Take the following user story and convert it into 2 clear, detailed, and developer ready variation.
            Include important modules, endpoints, and interactions in the prompt.
            User story: {user_story}
            Output should be in the following list format and NOT MORE THAN 300 words:
            [<user story 1>,<user story 2>]
            The FIRST user story should be simple and concise - not more than 100 words with only a FEW services. No commentary. No markdown. ONLY THE OUTPUT.
            '''
            refiner_prompt = PromptTemplate(
                input_variables=['user_story'],
                template=refiner_template)

            model = ChatGoogleGenerativeAI(
            model = "gemini-2.0-flash",
            google_api_key = os.getenv("GEMINI_API_KEY_1"),
            temperature=0.4
        )
            # refiner_chain = LLMChain(llm=model,prompt=refiner_prompt)
            refiner_chain = refiner_prompt | model

            refined_output_content = refiner_chain.invoke(input = {"user_story": user_story})
            refined_output = refined_output_content.content
            #refined_output = refiner_chain.run(user_story=user_story)
            refined_output = json.loads(refined_output)
            refined_output.append(user_story)
            options = refined_output
            with open("session_state.json","w") as f:
                json.dump(options,f)

        st.success("User story variations generated! Please select one below.")
    else:
        options = [user_story]
        with open("session_state.json","w") as f:
            json.dump(options,f)

try:
    with open("session_state.json","r") as f:
        d = json.load(f)
except:
    pass
options = d
if len(options)>1:
    st.subheader("📝 Select Your Preferred User Story")
    with st.form("prompt form"):
        user_story = st.radio("Choose the user story to proceed with:",options)
        submit_story = st.form_submit_button("🎯 Generate Microservices", use_container_width=True, type="primary")
elif len(options)==1:
    submit_story=True

        

if submit_story:
        logger.info("Prompts have been generated")
        with open('session_state.json',"w") as f:
            json.dump({},f)
        session_manager = SessionManager()
        if 'session_id' not in st.session_state:
            st.session_state.session_id = session_manager.create_session()
        session_id = st.session_state.session_id
        
        # Create progress bar and status text placeholders
        progress_bar = st.progress(0)
        status_text = st.empty()
        percentage_text = st.empty()

        # Define progress callback function
        def update_progress(progress: int, message: str):
            """Update the progress bar and status text"""
            progress_bar.progress(progress)
            percentage_text.text(f"Progress: {progress}%")
            status_text.text(message)

        try:
            logger.info("Starting agent workflow execution")
            result = None

            # Initialize progress
            update_progress(0, "Initializing workflow...")

           #result = run_all_agents(user_story, language, progress_callback=update_progress)
           #hread = session_manager.start_thread(session_id, run_agents_thread, session_id, user_story, language)
           #result = session_manager.get_state(session_id).get("generation_result")
           #session_state_data = session_manager.get_session_state(session_id)
           #result = session_state_data.get("generation_result")
            thread = session_manager.start_thread(
                session_id,
                run_agents_thread,
                session_id,
                user_story,
                language
            )

            # POLL PROGRESS LIVE
            while thread.is_alive():
                progress, message = session_manager.get_progress(session_id)
                progress_bar.progress(progress)
                percentage_text.text(f"Progress: {progress}%")
                status_text.text(message)

                # Prevent UI freeze
                time.sleep(0.1)

            # After thread is done, read results
            session_state_data = session_manager.get_session_state(session_id)
            result = session_state_data.get("result")
            error = session_state_data.get("error")

            if error:
                st.error(f"An error occurred: {error}")
            else:
                st.success("Microservice generation complete!")

            if result:
            # Store result and language in session state
                st.session_state.generation_result = result
                st.session_state.selected_language = language

                folder_name = os.path.relpath(result.get("output_dir", "output"), start=".")




                logger.info(f"Code generation completed successfully. Output directory: {folder_name}")
                

            # Clear progress indicators and show success
                progress_bar.empty()
                status_text.empty()
                percentage_text.empty()

                st.success("Code generation complete")
                st.info(f"Files saved to: `{folder_name}`")

        except Exception as e:
            logger.error(f"Error during code generation: {str(e)}", exc_info=True)

            # Clear progress indicators on error
            progress_bar.empty()
            status_text.empty()
            percentage_text.empty()

            st.error(f"An error occurred during code generation: {str(e)}")
            result = None  # Ensure result is set to None on error

# Display results from session state (persists across reruns from download buttons)

if st.session_state.generation_result is not None:
        
       #result = st.session_state.generation_result
        language = st.session_state.selected_language

        # Only display results if generation was successful
        if result is not None:
            st.subheader("Features & Services")

            features = result.get("features", [])
            services = result.get("services", [])
            logger.info(f"Generated {len(features)} features and {len(services)} services")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown('### Features')
                for i, feat in enumerate(result.get("features", [])):
                    st.markdown(f"- **{i+1}.** {feat}")
            with col2:
                st.markdown('### Services')
                for i, svc in enumerate(result.get("services", [])):
                    st.markdown(f"- **{i+1}.** {svc}")

            arch_hints = result.get("architecture_hints", {})
            non_empty_hints = {k: v for k, v in arch_hints.items() if v.lower() != "none"}
            if non_empty_hints:
                st.markdown("#### User Specified Architecture Hints")
                for k, v in non_empty_hints.items():
                    st.markdown(f"- **{k.replace('_', ' ').title()}**: `{v}`")

            st.markdown("#### Architecture Configuration")
            arch = result.get("architecture_config", {})
            st.markdown(f"""
            - **Architeture**: `{arch.get('architecture')}`
            - **Database**: `{arch.get('database')}`
            - **Messaging**: `{arch.get('messaging')}`
            - **Cache**: `{arch.get('cache')}`
            - **API Gateway**: `{arch.get('api_gateway')}`
            - **Service Discovery**: `{arch.get('service_discovery')}`
            """)

            # Directory Tree Section
            st.subheader("📂 Project Structure")
            st.markdown("Visual representation of the generated project folder structure:")

            # Generate and display the directory tree
            directory_tree = generate_directory_tree(result, language)
            st.code(directory_tree, language="")

            st.info("💡 **Tip:** This structure matches the organization in the downloadable ZIP file.")

            st.subheader("📄 Generated Code Preview")
            for service, files in result.get("service_outputs", {}).items():
                with st.expander(f"🔧 {service}"):
                    # Controller
                    controller_code = files.get("controller", "")
                    col1, col2 = st.columns([5, 1])
                    with col1:
                        st.markdown("**Controller**")
                    with col2:
                        if controller_code:
                            st.download_button(
                                label="⬇️",
                                data=controller_code,
                                file_name=f"{service}Controller{get_file_extension(language)}",
                                mime="text/plain",
                                key=f"download_controller_{service}",
                                help="Download Controller",
                                use_container_width=True
                            )
                    st.code(controller_code, language=language.lower())

                    st.divider()

                    # Service
                    service_code = files.get("service", "")
                    col1, col2 = st.columns([5, 1])
                    with col1:
                        st.markdown("**Service**")
                    with col2:
                        if service_code:
                            st.download_button(
                                label="⬇️",
                                data=service_code,
                                file_name=f"{service}Service{get_file_extension(language)}",
                                mime="text/plain",
                                key=f"download_service_{service}",
                                help="Download Service",
                                use_container_width=True
                            )
                    st.code(service_code, language=language.lower())

                    st.divider()

                    # Model
                    model_code = files.get("model", "")
                    col1, col2 = st.columns([5, 1])
                    with col1:
                        st.markdown("**Model**")
                    with col2:
                        if model_code:
                            st.download_button(
                                label="⬇️",
                                data=model_code,
                                file_name=f"{service}Model{get_file_extension(language)}",
                                mime="text/plain",
                                key=f"download_model_{service}",
                                help="Download Model",
                                use_container_width=True
                            )
                    st.code(model_code, language=language.lower())

            st.subheader("📋 Swagger YAMLs")
            for service, doc in result.get("swagger_outputs", {}).items():
                with st.expander(f"📄 {service} Swagger"):
                    swagger_content = doc.get("content", "")
                    col1, col2 = st.columns([5, 1])
                    with col1:
                        st.markdown("**Swagger Documentation**")
                    with col2:
                        if swagger_content:
                            st.download_button(
                                label="⬇️",
                                data=swagger_content,
                                file_name=f"{service}Swagger.yaml",
                                mime="application/x-yaml",
                                key=f"download_swagger_{service}",
                                help="Download Swagger YAML",
                                use_container_width=True
                            )
                    st.code(swagger_content, language="yaml")

            st.subheader("🧪 Unit Tests")
            for service, test in result.get("test_outputs", {}).items():
                with st.expander(f"🧪 {service} Test"):
                    test_content = test.get("content", "")
                    col1, col2 = st.columns([5, 1])
                    with col1:
                        st.markdown("**Unit Test**")
                    with col2:
                        if test_content:
                            st.download_button(
                                label="⬇️",
                                data=test_content,
                                file_name=f"{service}Test{get_test_extension(language)}",
                                mime="text/plain",
                                key=f"download_test_{service}",
                                help="Download Test",
                                use_container_width=True
                            )
                    st.code(test_content, language=language.lower())

            # Download All button
            st.divider()
            st.subheader("📦 Download Complete Project")

            col1, col2, col3 = st.columns([2, 2, 2])
            with col2:
                # Create ZIP archive
                zip_data = create_zip_archive(result, language)
                st.download_button(
                    label="📦 Download All Files as ZIP",
                    data=zip_data,
                    file_name="microservices_project.zip",
                    mime="application/zip",
                    key="download_all_zip",
                    help="Download all generated files in a ZIP archive",
                    use_container_width=True,
                    type="primary"
                )

            st.info("💡 **Tip:** The ZIP file contains all generated files organized in folders: `services/`, `swagger/`, and `tests/`")
            logger.info(f"[THREAD] Completed session ID: {session_id}")
            session_manager.update_progress(session_id, 100, "Complete - All files generated successfully")
            finished = True
            st.session_state.finished = True

            # Initialize fields only once






if st.session_state.finished:
            st.subheader("🧑‍💻 Human Review & Feedback")


            with st.form("human_feedback_form"):

                st.markdown("### 🔍 Testcase Feedback")
                st.session_state.feedback_tests = st.text_area(
                    "Feedback on generated testcases:",
                    value=st.session_state.feedback_tests,
                    height=120
                )

                st.markdown("### 💻 Code Quality Feedback")
                st.session_state.feedback_code = st.text_area(
                    "Feedback on generated microservice code:",
                    value=st.session_state.feedback_code,
                    height=120
                )

                st.markdown("### 🏗 Architecture Feedback")
                st.session_state.feedback_architecture = st.text_area(
                    "Feedback on architecture choices:",
                    value=st.session_state.feedback_architecture,
                    height=120
                )

                st.markdown("### 📘 Documentation Feedback")
                st.session_state.feedback_docs = st.text_area(
                    "Feedback on Swagger & documentation:",
                    value=st.session_state.feedback_docs,
                    height=120
                )

                submitted_feedback = st.form_submit_button("💾 Save Feedback")


if submitted_feedback:
    # Map feedback to match new schema keys
    feedback_payload = {
        "planning": st.session_state.feedback_architecture,  # Assuming architecture feedback maps to planning
        "codegen": st.session_state.feedback_code,
        "swagger": st.session_state.feedback_docs,
        "tests": st.session_state.feedback_tests
    }
    result = st.session_state.generation_result
    # Extract agent results for each agent
    agent_outputs = {
        "planning": result.get("planning_output", result.get("architecture_config", {})),
        "codegen": result.get("codegen_output", result.get("service_outputs", {})),
        "swagger": result.get("swagger_output", result.get("swagger_outputs", {})),
        "tests": result.get("tests_output", result.get("test_outputs", {}))
    }

    save_feedback(
        session_id=st.session_state.session_id,
        user_story=user_story,
        language=st.session_state.selected_language,
        agent_result=agent_outputs,
        feedback=feedback_payload
    )

    st.success("✅ Feedback saved successfully!")


