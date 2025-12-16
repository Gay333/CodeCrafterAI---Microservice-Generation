from typing import Dict, List, TypedDict, Annotated, Any
import os
import re
import json
from utils.logger import get_logger

# Initialize logger
logger = get_logger(__name__)

class CodeCrafterState(TypedDict):
    """TODO: Define TypedDict schema with user input, planning results, codegen results, swagger results, tests results, and status flags."""

    
    user_story: Annotated[str,"User story input - description of the problem and requirements from user"]
    language:Annotated[str,"User input for requirement of programming language"]
    features:Annotated[List[str],"Features required in the microservices"]
    services:Annotated[List[str],"Services required for the use case"]
    architecture_hints:Annotated[Dict[Any,Any],"Hints for architecture"]
    architecture_config:Annotated[Dict[Any,Any],"Configuration for architecture"]
    planning_error:Annotated[str,"Errors in Planning"]
    service_outputs: Annotated[Dict[Any,Any],"Output of services"]
    codegen_error: Annotated[str,"Errors in code generation"]
    swagger_outputs:Annotated[Dict[Any,Any],"Output of swagger documentation agent"]
    swagger_error:Annotated[str,"Error in swagger generation"]
    test_outputs:Annotated[Dict[Any,Any],"Outputs of test agents"]
    test_error:Annotated[str,"Errors in unit testing"]
    output_base:Annotated[str,"Output overall"]
    output_dir:Annotated[str,"Output directory"]
    planning_complete:Annotated[bool, "Checking if planning is complete"]
    codegen_complete:Annotated[bool, "Checking if codegen is complete"]
    swagger_complete:Annotated[bool, "Checking if swagger is complete"]
    tests_complete:Annotated[bool, "Checking if tests are complete"]
    error_occurred:Annotated[bool, "Checking if errors are complete"]

    


def slugify(text: str) -> str:
    """TODO: Convert text to safe filename slug (max 50 chars, alphanumeric and underscore only)."""


    text = text.lower().strip()
    text=re.sub(r'[^a-z0-9]','_',text)
    text=text[:50]
    text = text.rstrip('_')
    return text if text else "story"
    


def save_file(path: str, content: str):
    """TODO: Save content to file, creating parent directories if needed."""


    try:
        logger.debug(f"Saving file: {path}")
        os.makedirs(os.path.dirname(path),exist_ok=True)
        with open(path,"w",encoding="utf-8") as f:
            f.write(content)
        logger.debug(f"File saved successfully: {path}")
    except Exception as e:
        logger.error(f"Error saving file {path}: {e}", exc_info=True)
        print(f"Error in saving file {path}: {e}")

    


def write_all_outputs(output_dir: str, service_outputs: Dict[str, Dict[str, str]],
                      swagger_outputs: Dict[str, Dict[str, str]],
                      test_outputs: Dict[str, Dict[str, str]]):
    """TODO: Persist all generated outputs (code, swagger, tests) to filesystem in organized directory structure."""

    logger.info(f"Writing all outputs to directory: {output_dir}")
    logger.debug(f"Service outputs: {len(service_outputs)}, Swagger outputs: {len(swagger_outputs)}, Test outputs: {len(test_outputs)}")

    os.makedirs(output_dir,exist_ok=True)
    def ensure_extension(file_name:str,default_ext:str):
        '''
        if file name has no extension, apply the default extension in default_ext.
        If it has one, do nothing
        '''
        
        if default_ext=='.yaml':
            return file_name+default_ext
        else:
            return file_name+"."+get_file_extension(default_ext)
        

    #Save service outputs
    logger.info(f"Saving service outputs for {len(service_outputs)} services")
    for service_name, files in service_outputs.items():

        service_dirs = os.path.join(output_dir, "services",service_name)
        os.makedirs(service_dirs, exist_ok=True)
        logger.debug(f"Processing service: {service_name}")
        
        lang = files['language']
        
        for file_name, content in files.items():
            

            final_name = ensure_extension(file_name,lang)
            
            file_path = os.path.join(service_dirs, final_name)
            save_file(file_path,content)
        logger.info(f"Service {service_name} files saved successfully")
    #Save Swagger files
    logger.info(f"Saving Swagger documentation for {len(swagger_outputs)} services")
    for service_name, files in swagger_outputs.items():
        swagger_dir = os.path.join(output_dir,"swagger",service_name)
        os.makedirs(swagger_dir,exist_ok=True)
        logger.debug(f"Processing Swagger for service: {service_name}")
        for file_name, content in files.items():
            final_name = ensure_extension(file_name,".yaml")
            file_path = os.path.join(swagger_dir, final_name)
            save_file(file_path,content)
        logger.info(f"Swagger documentation for {service_name} saved successfully")

    #Save Test Files
    logger.info(f"Saving test files for {len(test_outputs)} services")
    for service_name, files in test_outputs.items():
        test_dir = os.path.join(output_dir,"tests",service_name)
        os.makedirs(test_dir,exist_ok=True)
        
        logger.debug(f"Processing tests for service: {service_name}")
        for file_name, content in files.items():
            final_name = ensure_extension(file_name,lang)
            
            file_path = os.path.join(test_dir,final_name)
            save_file(file_path,content)
        logger.info(f"Test files for {service_name} saved successfully")

    logger.info(f"All outputs successfully written to {output_dir}")



def get_file_extension(language: str) -> str:
    """TODO: Map programming language name to file extension."""

    mapping = {
        'java' : 'java',
        'nodejs': 'js',
        '.net':'cs',
        'python':'py',
        'go':'go',
        'php':'php',
        'ruby':'rb',
        'kotlin':'kt'
    }
    lang = language.strip().lower()
    
    return mapping.get(lang,"txt")
    
