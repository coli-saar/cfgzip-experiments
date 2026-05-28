
import io
import re
from tokenize import tokenize, INDENT, DEDENT, NAME


# copied and modified from: https://github.com/mathialo/bython/


def _convert_multiline_comments(code):
    """Convert triple-quoted string literals used as comments into # comment lines."""
    def replacer(m):
        indent = m.group(1)
        content = m.group(2) if m.group(2) is not None else m.group(3)
        lines = [l.strip() for l in content.split('\n')]
        # Drop leading/trailing blank lines from the docstring content
        while lines and not lines[0]:
            lines.pop(0)
        while lines and not lines[-1]:
            lines.pop()
        return '\n'.join(indent + '# ' + l if l else '' for l in lines)

    return re.sub(
        r'^([ \t]*)(?:"""(.*?)"""|\'\'\'(.*?)\'\'\')\s*$',
        replacer,
        code,
        flags=re.MULTILINE | re.DOTALL
    )


def _strip_type_annotations(code):
    """Remove type annotations from function definitions and typing imports in Python source code."""
    lines = code.split('\n')
    result = []
    for line in lines:
        if re.match(r'[ \t]*(?:import\s+typing|from\s+typing\s+import)\b', line):
            continue
        if re.match(r'[ \t]*def ', line):
            # Remove return type annotation:  ) -> Type:  =>  ):
            line = re.sub(r'\)\s*->[^:]*:', '):', line)
            # Remove parameter annotations:  name: Type  =>  name
            # Handles nested brackets like Dict[str, List[int]]
            line = re.sub(
                r'(\w+)\s*:\s*(?:[^\[\],()=]|\[(?:[^\[\]]|\[[^\]]*\])*\])+(?=[,)=])',
                r'\1', line)
        result.append(line)
    return '\n'.join(result).lstrip()


def reverse_parse(code):
    """
    Changes a Python string to a Bython string

    All semantically significant whitespace resulting in a change
    in indentation levels will have a matching opening or closing
    curly-brace.

    Args:
        code (str):     Python source code as a string

    Returns:
        str:            Bython source code as a string
    """
    code = _convert_multiline_comments(code)
    code = _strip_type_annotations(code)

    # Encode string to bytes and split into lines
    encoded = code.encode("utf-8")
    inlines = encoded.splitlines(keepends=True)

    # Store and format the contents for later modification
    for index, line in enumerate(inlines):
        inlines[index] = line.decode("utf-8")
        inlines[index] = inlines[index].rstrip()

    # Tokenize from bytes buffer
    infile = io.BytesIO(encoded)
    tokens = list(tokenize(infile.readline))

    # Stores a list of tuples for INDENT/DEDENT
    # (token, line_number, position_in_line)
    indent_tracker = []

    # Track line by line the indentation position.
    # Populates indent_tracker, using indent_levels as a stack
    # to properly record whitespace for each bython brace.
    indent_levels = []
    position = 0
    line_of_last_name_token = 0
    max_indent = 0

    for token in tokens:
        current_line = token.start[0]
        if ((token.exact_type == NAME)
                and line_of_last_name_token != current_line):
            line_of_last_name_token = current_line
            position = token.start[1]

        if (token.exact_type == INDENT):
            indent_levels.append(position)
            indent_tracker.append((INDENT, current_line, position))

        if (token.exact_type == DEDENT):
            indent_tracker.append((DEDENT, current_line, indent_levels.pop()))

        if (len(indent_levels) > max_indent):
            max_indent = len(indent_levels)

    # Add curly braces where necessary to create our bython file
    extra = 0

    for indent in indent_tracker:
        token = indent[0]
        index = indent[1]
        position = indent[2]

        inlines.insert(
            index + extra - 1,
            " " * position
            + ("}", "{")[token == INDENT]
        )

        extra += 1

    # Combine lines to one string
    entire_file = "\n".join(inlines)

    # Quick fix to solve problem with remaining colons, should be reworked to
    # something more elegant
    entire_file = re.sub(r"\s*:", "", entire_file)

    # Another quick fix solving the problem with inline comments, (see issue 14
    # on github). This also makes the indentation style Java-style instead of
    # Allman-style as before (see https://en.wikipedia.org/wiki/Indentation_style)
    entire_file = re.sub(r"((?:\s*#\s*.*\n?)*)?\n\s*{", r" {\1", entire_file)

    # Fix issue with where the closing braces are placed. Search for places where
    # the following three things appear: (newlines) ((indented) curly brace) (newline)
    # and invert the order.
    for i in range(max_indent):
        entire_file = re.sub(r"(\n+)([ \t]*})(\n)", r"\3\2\1", entire_file)

    # Add semicolons to lines that don't open or close a block
    entire_file = re.sub(r"(?m)^([ \t]*(?!#)\S.*?)(?<![{}\s])$", r"\1;", entire_file)

    return entire_file


def parse(code, add_true_line=False, change_imports=None):
    """
    Converts a bython string to a python string.

    Args:
        code (str):                 Bython source code as a string.
        add_true_line (boolean):    Whether to add a line at the top of the
                                    file, adding support for C-style true/false
                                    in addition to capitalized True/False.
        change_imports (dict):      Names of imported bython modules, and their
                                    python alternative.

    Returns:
        str:                        Python source code as a string.
    """
    indentation_level = 0
    indentation_sign = "    "

    infile_str_raw = "true=True; false=False;\n" + code if add_true_line else code

    # Add 'pass' where there is only a {}.
    #
    # DEPRECATED FOR NOW. This way of doing
    # it is causing a lot of problems with {} in comments. The feature is removed
    # until I find another way to do it.

    # infile_str_raw = re.sub(r"{[\s\n\r]*}", "{\npass\n}", infile_str_raw)

    # Fix indentation
    infile_str_indented = ""
    for line in infile_str_raw.split("\n"):
        # Search for comments, and remove for now. Re-add them before writing to
        # result string
        m = re.search(r"[ \t]*(#.*$)", line)

        # Make sure # sign is not inside quotations. Delete match object if it is
        if m is not None:
            m2 = re.search(r"[\"'].*#.*[\"']", m.group(0))
            if m2 is not None:
                m = None

        if m is not None:
            add_comment = m.group(0)
            line = re.sub(r"[ \t]*(#.*$)", "", line)
        else:
            add_comment = ""

        # skip empty lines:
        if line.strip() in ('\n', '\r\n', ''):
            infile_str_indented += indentation_level * indentation_sign + add_comment.lstrip() + "\n"
            continue

        # remove existing whitespace:
        line = line.lstrip()

        # Leading `}` close the previous block — decrement before indenting
        leading_close = len(line) - len(line.lstrip('}'))
        total_open = line.count('{')
        total_close = line.count('}')
        # `{...}` pairs on the same line are inline blocks — net zero
        inline_pairs = min(total_open, total_close - leading_close)
        trailing_open = total_open - inline_pairs

        indentation_level -= leading_close

        # Add indentation
        line = indentation_sign * indentation_level + line

        indentation_level += trailing_open

        # Replace { with : and remove }
        line = re.sub(r"[\t ]*{[ \t]*", ":", line)
        line = re.sub(r"}[ \t]*", "", line)
        line = re.sub(r"\n:", ":", line)

        infile_str_indented += line + add_comment + "\n"

    # Support for extra, non-brace related stuff
    infile_str_indented = re.sub(r"else\s+if", "elif", infile_str_indented)
    infile_str_indented = re.sub(r";[ \t]*\n", "\n", infile_str_indented)

    # Split inline compound statements onto separate lines, e.g. "if cond:body" -> "if cond:\n    body"
    def _split_inline(m):
        header, body = m.group(1), m.group(2).strip()
        indent = re.match(r'^([ \t]*)', header).group(1)
        return header + '\n' + indent + indentation_sign + body

    infile_str_indented = re.sub(
        r'^([ \t]*(?:if|elif|else|for|while|with|try|except|finally)\b[^:\n]*:)([ \t]*\S[^\n]*)$',
        _split_inline,
        infile_str_indented,
        flags=re.MULTILINE
    )

    # Change imported names if necessary
    if change_imports is not None:
        for module in change_imports:
            infile_str_indented = re.sub("(?<=import\\s){}".format(module),
                                         "{} as {}".format(change_imports[module], module), infile_str_indented)
            infile_str_indented = re.sub("(?<=from\\s){}(?=\\s+import)".format(module), change_imports[module],
                                         infile_str_indented)

    return infile_str_indented
