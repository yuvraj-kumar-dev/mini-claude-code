import argparse
import os
import sys
import json
import subprocess
from pathlib import Path

from openai import OpenAI

API_KEY = os.getenv("GEMINI_API_KEY")
BASE_URL = os.getenv("GEMINI_BASE_URL", default="https://generativelanguage.googleapis.com/v1beta/openai/")

MODEL = os.getenv("GEMINI_MODEL", default="gemini-flash-latest")

BASE_DIR = Path.cwd()
SKILLS_DIR = BASE_DIR / ".claude" / "skills"


def get_skill(prompt):
    if not prompt.startswith("/"):
        return None, None

    skill_name = prompt.split(maxsplit=1)[0][1:]
    arguments = prompt.split(maxsplit=1)[1] if len(prompt.split(maxsplit=1)) > 1 else ""
    return skill_name, arguments


def load_skill_body(skill_name):

    skill_path = SKILLS_DIR / skill_name / "SKILL.md"
    if not skill_path.exists():
        raise RuntimeError(f"Skill {skill_name} does not exist.")

    with open(skill_path, "r") as f:
        content = f.read()

        body = content.split("---", 2)[2].strip()
        return body



def load_skills():
    skills = []
    for skill in SKILLS_DIR.glob("*/SKILL.md"):
        with open(skill, "r") as f:
            content = f.read()

        formatter = content.split("---", 2)[1].strip()

        for line in formatter.splitlines():
            if line.startswith("name:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("description:"):
                description = line.split(":", 1)[1].strip()

        skills.append({"name": name, "description": description})
    return skills 


def resolve_skill_invoke(prompt, available_skills):
    skill_names = {s["name"] for s in available_skills}

    tokens = prompt.split()

    invoked_skills = []
    i = 0

    while i < len(tokens):
        token = tokens[i]
        if token.startswith("/"):
            skill_name = token[1:]
            if skill_name in skill_names:
                invoked_skills.append(skill_name)
                i += 1
                continue
        i += 1

    if not invoked_skills:
        return [], prompt

    arguments = " ".join(tokens[i:])

    return invoked_skills, arguments


    
def substitute_args(skill_body, arguments):

    args = arguments.split()

    for i, arg in enumerate(args):
        skill_body = skill_body.replace(f"$ARGUMENTS[{i}]", arg)
        skill_body = skill_body.replace(f"${i}", arg)

    skill_body = skill_body.replace("$ARGUMENTS", arguments)

    return skill_body


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set. Put it in app/.env or export it in your shell.")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    available_skills = load_skills()

    skills_desc = "\n".join(f"- {s["name"]} {s["description"]}" for s in available_skills)

    system_message = {"role": "system", "content": f"You are a helpful assistant that can deploy services. You have access to the following skills:\n{skills_desc}"}

    invoked_skill, arguments = resolve_skill_invoke(args.p, available_skills)

    if invoked_skill:
        for skill in invoked_skill:
            skill_body = load_skill_body(skill)
            skill_body = substitute_args(skill_body, arguments)
            user_messages = {"role": "user", "content": f"You have been invoked to run the {skill} skill. Here is the skill description:\n{skill_body}\n\nThe user has provided the following input:\n{args.p}"}

    else:
        user_messages = {"role": "user", "content": args.p}

    messages = [system_message, user_messages]


    while True:

        chat = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=[
                {"type": "function",
                "function": {
                    "name": "Read",
                    "description": "Read the contents of a file",
                    "parameters": {
                        "type": "object",
                        "properties":{
                                "path": {
                                    "type": "string",
                                    "description": "The path to the file to read"
                                }
                        },
                        "required": ["path"]
                    }
                }},

                {
                    "type": "function",
                    "function": {
                        "name": "Write",
                        "description": "Write the contents to a file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {
                                    "type": "string",
                                    "description": "The path to the file to write"
                                },
                                "content": {
                                    "type": "string",
                                    "description": "The content to write to the file"
                                }
                            },
                            "required": ["path", "content"]
                        }
                    }
                },

                {"type": "function",
                "function": {
                    "name": "Bash",
                    "description": "Run a bash command",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "The bash command to run"
                            }
                        },
                        "required": ["command"]
                    }
                } }
            ]
        )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")


        response = chat.choices[0].message
        response_message = chat.choices[0].message

        message_dict = {"role": response_message.role, "content": response_message.content}

        if hasattr(response_message, "tool_calls") and response_message.tool_calls:
            message_dict["tool_calls"] = []
            for tool_call in response_message.tool_calls:
                tc = {
                    "id": tool_call.id,
                    "type": tool_call.type,
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments
                    }
                }
                # Gemini 3 puts a thought_signature in a non-standard `extra_content`
                # field; it MUST be echoed back or the next request returns a 400.
                extra = (tool_call.model_extra or {}).get("extra_content")
                if extra:
                    tc["extra_content"] = extra
                message_dict["tool_calls"].append(tc)

        messages.append(message_dict)
        if not message_dict.get("tool_calls"):
            print(response.content)
            break


        for toolcall in chat.choices[0].message.tool_calls or []:
            args = json.loads(toolcall.function.arguments)
            if toolcall.function.name == "Read":
                with open(args["path"], "r") as f:
                    result = f.read()
                    messages.append({"role": "tool", "tool_call_id": toolcall.id, "content": result})

            elif toolcall.function.name == "Write":
                with open(args["path"], "w") as f:
                    f.write(args["content"])
                    messages.append({"role": "tool", "tool_call_id": toolcall.id, "content": ""})

            elif toolcall.function.name == "Bash":
                result = subprocess.run(args["command"], shell=True, capture_output=True, text=True)
                messages.append({"role": "tool", "tool_call_id": toolcall.id, "content": result.stdout + result.stderr} )


if __name__ == "__main__":
    main()
