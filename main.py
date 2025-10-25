from typing import List
from markdown_it import MarkdownIt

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
      """将tokens完美转换为markdown并保存到文件"""
      print("  [tokens_to_file] 开始处理tokens...")
      print(f"  [tokens_to_file] 输入token数量: {len(tokens)}")

      def extract_content(tokens):
          """递归提取token内容并重建markdown结构"""
          print(f"    [extract_content] 开始处理 {len(tokens)} 个tokens...")
          result = []
          i = 0
          processed_count = 0

          while i < len(tokens):
              token = tokens[i]
              processed_count += 1

              if token.children:
                  print(f"      -> 有 {len(token.children)} 个children")

              # 处理段落
              if token.type == 'paragraph_open':
                  print("      -> 发现段落")
                  if i + 1 < len(tokens) and tokens[i + 1].type == 'inline':
                      print("      -> 找到inline token，提取段落内容")
                      # 提取段落内容
                      inline_token = tokens[i + 1]
                      if inline_token.children:
                          print(f"      -> inline token有 {len(inline_token.children)} 个children")
                          para_content = ''.join(
                              child.content for child in inline_token.children
                              if child.type == 'text' and child.content
                          )
                          print(f"      -> 从children提取内容: '{para_content[:50]}...'")
                      elif inline_token.content:
                          para_content = inline_token.content
                          print(f"      -> 从inline.content提取内容: '{para_content[:50]}...'")
                      else:
                          para_content = ""
                          print("      -> 没有找到内容")

                      result.append(para_content)
                      result.append("\n\n")  # 段落间隔
                      print(f"      -> 段落处理完成，i从{i}跳到{i+3}")
                      i += 3  # 跳过 paragraph_open, inline, paragraph_close
                      continue

              # 处理标题
              elif token.type == 'heading_open':
                  if i + 1 < len(tokens) and tokens[i + 1].type == 'inline':
                      level = int(token.tag[1])  # h1->1, h2->2
                      inline_token = tokens[i + 1]

                      # 提取标题内容
                      if inline_token.children:
                          heading_content = ''.join(
                              child.content for child in inline_token.children
                              if child.type == 'text' and child.content
                          )
                      elif inline_token.content:
                          heading_content = inline_token.content
                      else:
                          heading_content = ""

                      result.append(f"{'#' * level} {heading_content}\n\n")
                      i += 3  # 跳过 heading_open, inline, heading_close
                      continue

              # 处理无序列表控制
              elif token.type == 'bullet_list_open':
                  print("      -> 跳过无序列表控制token")
                  i += 1
                  continue

              # 处理有序列表控制
              elif token.type == 'ordered_list_open':
                  print("      -> 跳过有序列表控制token")
                  i += 1
                  continue

              # 处理列表关闭
              elif token.type in ['bullet_list_close', 'ordered_list_close']:
                  print(f"      -> 跳过列表关闭token: {token.type}")
                  i += 1
                  continue

              # 处理列表项
              elif token.type == 'list_item_open':
                  if i + 1 < len(tokens) and tokens[i + 1].type == 'inline':
                      inline_token = tokens[i + 1]

                      # 提取列表项内容
                      if inline_token.children:
                          item_content = ''.join(
                              child.content for child in inline_token.children
                              if child.type == 'text' and child.content
                          )
                      elif inline_token.content:
                          item_content = inline_token.content
                      else:
                          item_content = ""

                      result.append(f"- {item_content}\n")
                      i += 3  # 跳过 list_item_open, inline, list_item_close
                      continue

              # 处理代码块
              elif token.type == 'code_block':
                info = token.info if token.info else ''
                result.append(f"```\n{token.content}\n```\n\n")
                i += 1
                continue

              # 处理围栏代码块
              elif token.type == 'fence':
                info = token.info if token.info else ''
                result.append(f"```{info}\n{token.content}\n```\n\n")
                i += 1
                continue

              # 处理分割线
              elif token.type == 'hr':
                  result.append("---\n\n")
                  i += 1
                  continue

              # 处理直接文本内容
              elif token.type == 'text':
                  result.append(token.content)
                  i += 1
                  continue

              else:
                  print(f"      -> 跳过未知token类型: {token.type}")
                  # 跳过其他结构token
                  i += 1

              # 安全检查：防止无限循环
              if processed_count > len(tokens) * 2:
                  print(f"    [extract_content] 警告：处理次数过多({processed_count})，强制退出")
                  print(f"    [extract_content] 当前i={i}, tokens长度={len(tokens)}")
                  break

              # 每100次处理显示进度
              if processed_count % 100 == 0:
                  print(f"    [extract_content] 进度：已处理 {processed_count} 次，当前i={i}")

          print(f"    [extract_content] 处理完成，返回结果长度: {len(''.join(result))}")
          return ''.join(result)

      # 提取markdown内容
      print("  [tokens_to_file] 开始提取markdown内容...")
      markdown_content = extract_content(tokens)
      print(f"  [tokens_to_file] 提取完成，内容长度: {len(markdown_content)} 字符")

      # 保存到文件
      print("  [tokens_to_file] 开始保存到文件...")
      output_path = "output.md"  # 输出文件名

      try:
          with open(output_path, 'w', encoding='utf-8') as f:
              f.write(markdown_content)
          print(f"  [tokens_to_file] 文件保存成功: {output_path}")
      except Exception as e:
          print(f"  [tokens_to_file] 保存文件失败: {e}")
          return markdown_content

      print("  [tokens_to_file] 函数执行完成")
      return markdown_content

if __name__ == '__main__':
    token_processor = Tokens()
    tokens = token_processor.extract('test.md')
    type_list = []
    for i in range(len(tokens)):
        if tokens[i].type not in type_list:
            type_list.append(tokens[i].type)
    print(type_list)
        # if tokens[i].type == 'inline':
        #     old_content = tokens[i].content
        #     if old_content:
        #         tokens[i].content = old_content + "_translated"
        # i+=1

    

    
