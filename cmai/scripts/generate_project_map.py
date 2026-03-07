import ast
import os


def generate_map(startpath, output_file) -> None:
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# CMAI Project Map\n\n")
        f.write("Generated automatically to assist architectural overview.\n\n")

        for root, dirs, files in os.walk(startpath):
            if "__pycache__" in dirs:
                dirs.remove("__pycache__")
            if ".venv" in dirs:
                dirs.remove(".venv")

            level = root.replace(startpath, "").count(os.sep)
            indent = " " * 4 * (level)
            f.write(f"{indent}- **{os.path.basename(root)}/**\n")

            sub_indent = " " * 4 * (level + 1)
            for file in files:
                if file.endswith(".py"):
                    file_path = os.path.join(root, file)
                    f.write(f"{sub_indent}- {file}\n")

                    try:
                        with open(file_path, encoding="utf-8") as py_file:
                            node = ast.parse(py_file.read())

                        for item in node.body:
                            if isinstance(item, ast.ClassDef):
                                f.write(f"{sub_indent}    - `class {item.name}`\n")
                                for sub_item in item.body:
                                    if isinstance(sub_item, ast.FunctionDef):
                                        f.write(f"{sub_indent}        - `def {sub_item.name}()`\n")
                            elif isinstance(item, ast.FunctionDef):
                                f.write(f"{sub_indent}    - `def {item.name}()`\n")
                    except Exception as e:
                        f.write(f"{sub_indent}    - *Error parsing file: {e}*\n")


if __name__ == "__main__":
    cmai_path = os.path.join(os.getcwd(), "cmai")
    output_path = os.path.join(os.getcwd(), "docs", "project_map.md")
    if not os.path.exists("docs"):
        os.makedirs("docs")
    generate_map(cmai_path, output_path)
