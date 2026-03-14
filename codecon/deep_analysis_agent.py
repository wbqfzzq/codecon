import pandas as pd
import anthropic
import time
from tqdm import tqdm
import os

from codecon.utils.FileReader import FileReader


def deep_analysis_agent(data_pred, key, task="请对以下文本进行深度分析，提取关键信息，分析语义、情感与逻辑结构。",
                        model="claude-opus-4-6", thinking=True):
    """
    使用 Claude 深度分析智能体对文本进行逐条深度分析。

    Parameters
    ----------
    data_pred : str
        待分析文件路径 (CSV/XLS/XLSX，需包含 'text' 列)
    key : str
        Anthropic API Key
    task : str
        分析任务描述，作为系统提示词传入模型
    model : str
        使用的 Claude 模型，默认 'claude-opus-4-6'
    thinking : bool
        是否启用深度自适应思考模式 (adaptive thinking)，默认 True

    Returns
    -------
    pandas.DataFrame
        包含原始文本及分析结果 ('analysis' 列) 的数据框

    Notes
    -----
    - 每处理 10 条自动保存一次，防止中途中断丢失进度
    - 若运行中出现异常 (网络、余额不足等)，等待 30 秒后自动重试
    - 最终结果保存至与 data_pred 同目录的 deep_analysis_Results.csv
    """
    data_loader = FileReader(data_pred)
    df = data_loader.read_pred_file()

    client = anthropic.Anthropic(api_key=key)

    directory = os.path.dirname(os.path.abspath(data_pred))
    output_path = os.path.join(directory, "deep_analysis_Results.csv")

    df["analysis"] = None
    count = 0
    progress_bar = tqdm(total=len(df), desc="深度分析进度", unit="texts")

    print("开始调用 Claude 深度分析智能体...")

    for i, row in df.iterrows():
        if count > 0 and count % 10 == 0:
            df.to_csv(output_path, index=False, encoding="utf-8-sig")
            print(f"分析结果已自动保存至 {output_path}")

        while True:
            try:
                create_kwargs = dict(
                    model=model,
                    max_tokens=8000,
                    system=task,
                    messages=[{"role": "user", "content": str(row["text"])}],
                )
                if thinking:
                    create_kwargs["thinking"] = {"type": "adaptive"}

                # 使用流式调用，避免长输出请求超时
                with client.messages.stream(**create_kwargs) as stream:
                    response = stream.get_final_message()

                # 提取文本块内容（跳过 thinking 块）
                result_text = next(
                    (block.text for block in response.content if block.type == "text"),
                    "",
                )

                df.at[i, "analysis"] = result_text
                count += 1
                progress_bar.update(1)
                time.sleep(0.5)
                break

            except Exception as e:
                print(f"发生异常: {e}")
                print("等待 30 秒后重试...")
                time.sleep(30)

    progress_bar.close()
    print("深度分析完成")
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"最终结果已保存至 {output_path}")
    return df
