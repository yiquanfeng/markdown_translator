from typing import List
from markdown_it import MarkdownIt
from openai import OpenAI

class Tokens():
    def __init__(self) -> None:
        pass
    def extract(self, filename: str):
        with open(filename, 'r', encoding='utf-8') as f:
            content = f.read()
        md = MarkdownIt()
        tokens = md.parse(content)
        return tokens
    
    def tokens_to_file(self, tokens: List):
        """
        Convert a list of markdown-it tokens back into a Markdown string.

        This is a minimal renderer that handles common token types seen in
        the provided tokens: headings, paragraphs, lists, list items, html_block,
        fence/code_block, hr, blockquote, and inline (text children).
        """
        out_lines: List[str] = []
        # helper to render inline tokens (children) into markdown text
        def render_inline(inline_token) -> str:
            if inline_token is None:
                return ''
            children = getattr(inline_token, 'children', None)
            if not children:
                return (getattr(inline_token, 'content', '') or '')

            parts: List[str] = []
            link_stack: List[str] = []
            for c in children:
                ctype = getattr(c, 'type', '')
                # plain text
                if ctype == 'text':
                    parts.append(c.content or '')
                elif ctype == 'code_inline':
                    parts.append('`' + (c.content or '') + '`')
                elif ctype == 'softbreak':
                    parts.append('\n')
                elif ctype == 'hardbreak':
                    parts.append('  \n')
                elif ctype == 'image':
                    # attrs may be list of pairs or dict
                    attrs = getattr(c, 'attrs', None) or {}
                    if isinstance(attrs, list):
                        attrs = dict(attrs)
                    src = attrs.get('src') or attrs.get('href') or ''
                    alt = (c.content or attrs.get('alt') or '')
                    title = attrs.get('title')
                    if title:
                        parts.append(f'![{alt}]({src} "{title}")')
                    else:
                        parts.append(f'![{alt}]({src})')
                elif ctype == 'link_open':
                    attrs = getattr(c, 'attrs', None) or {}
                    if isinstance(attrs, list):
                        attrs = dict(attrs)
                    href = attrs.get('href') or attrs.get('src') or ''
                    # start link
                    link_stack.append(href)
                    parts.append('[')
                elif ctype == 'link_close':
                    # close link
                    href = link_stack.pop() if link_stack else ''
                    parts.append(f']({href})' if href else ']()')
                elif ctype in ('em_open', 'em_close'):
                    parts.append('*')
                elif ctype in ('strong_open', 'strong_close'):
                    parts.append('**')
                else:
                    # fallback to any textual content property
                    if hasattr(c, 'content') and c.content:
                        parts.append(c.content)
            return ''.join(parts)
        i = 0
        while i < len(tokens):
            t = tokens[i]
            ttype = t.type

            if ttype == 'heading_open':
                # heading level is encoded in tag (e.g., 'h1')
                level = int(t.tag[1]) if t.tag and len(t.tag) > 1 and t.tag[0] == 'h' else 1
                # next token should be inline with the text
                text = ''
                if i + 1 < len(tokens) and tokens[i+1].type == 'inline':
                    text = render_inline(tokens[i+1])
                out_lines.append('{} {}'.format('#' * level, text.strip()))
                i += 1

            elif ttype == 'paragraph_open':
                # paragraph content is usually in next inline token(s)
                text = ''
                if i + 1 < len(tokens) and tokens[i+1].type == 'inline':
                    text = render_inline(tokens[i+1])
                out_lines.append(text.strip())
                i += 1

            elif ttype == 'bullet_list_open' or ttype == 'ordered_list_open':
                # handle list until list_close
                list_lines = []
                j = i + 1
                marker = '-' if ttype == 'bullet_list_open' else '1.'
                while j < len(tokens) and tokens[j].type != ('bullet_list_close' if ttype == 'bullet_list_open' else 'ordered_list_close'):
                    tt = tokens[j]
                    if tt.type == 'list_item_open':
                        # find inline child tokens inside this list item
                        # typically structure: list_item_open, paragraph_open?, inline, paragraph_close?, list_item_close
                        # scan forward for inline
                        k = j + 1
                        item_text = ''
                        while k < len(tokens) and tokens[k].type != 'list_item_close':
                            if tokens[k].type == 'inline':
                                item_text += render_inline(tokens[k])
                            k += 1
                        list_lines.append(f"- {item_text.strip()}")
                        j = k
                    else:
                        j += 1
                out_lines.extend(list_lines)
                i = j

            elif ttype == 'fence':
                # fenced code block
                info = getattr(t, 'info', '') or ''
                lang = info.split()[0] if info else ''
                out_lines.append(f"```{lang}".rstrip())
                content = getattr(t, 'content', '') or ''
                out_lines.append(content.rstrip('\n'))
                out_lines.append('```')

            elif ttype == 'html_block':
                # preserve raw HTML block
                content = getattr(t, 'content', '') or ''
                out_lines.append(content.rstrip('\n'))

            elif ttype == 'blockquote_open':
                # collect until blockquote_close
                j = i + 1
                b_lines = []
                while j < len(tokens) and tokens[j].type != 'blockquote_close':
                    if tokens[j].type == 'inline':
                        b_lines.append('> ' + render_inline(tokens[j]).strip())
                    j += 1
                out_lines.extend(b_lines)
                i = j

            elif ttype == 'hr':
                out_lines.append('---')

            elif ttype == 'inline':
                # inline outside paragraph (rare) - append content
                content = render_inline(t)
                if content.strip():
                    out_lines.append(content.strip())

            # else: ignore other token types (heading_close, paragraph_close, list_close, etc.)

            i += 1

        # join with double newlines between block elements for readability
        return '\n\n'.join([ln for ln in out_lines if ln is not None])

def translate(content:str):
    client = OpenAI(
        base_url='https://api.siliconflow.cn/v1',
        api_key='xxx your api key in siliconflow'
    )

    response = client.chat.completions.create(
        model="Qwen/Qwen3-14B",
        messages=[
            {"role": "system", "content": "你是一个对于英译中的高手，请翻译以下文本，且只返回翻译之后的结果，不包含其他任何信息"},
            {"role": "user", "content": content}
        ]
    )
    print(response.choices[0].message.content)
    return response.choices[0].message.content



if __name__ == '__main__':
    token_processor = Tokens()
    tokens = token_processor.extract('test.md')
    type_list = []
    for i in range(len(tokens)):
        if tokens[i].type not in type_list:
            # print(tokens[i])
            type_list.append(tokens[i].type)
        
        if tokens[i].type == 'inline':
            text_token = tokens[i].children[0]
            old_content = tokens[i].children[0].content
            if text_token.type == 'text':
                tokens[i].children[0].content = translate(old_content)
        i+=1

    md = token_processor.tokens_to_file(tokens)
    with open('translated.md', 'w', encoding='utf-8') as f:
        f.write(md)
    
