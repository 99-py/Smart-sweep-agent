import csv
import hashlib
import json
import os.path
from datetime import datetime
from langchain_core.tools import StructuredTool, tool
from api.context import current_session_id_var, current_user_id_var
from rag.rag_service import RagSummarizeService
from utils.config_handler import agent_conf
from utils.logger_handler import logger
from utils.path_tool import get_abs_path

_rag_service = None
user_ids = ["1001", "1002", "1003", "1004", "1005", "1006", "1007", "1008", "1009", "1010"]
_CITIES = ["北京", "上海", "广州", "深圳", "杭州"]
_CITY_WEATHER = {
    "北京": "晴天, 气温26度, 空气湿度50%, 南风1级, AQI 21, 最近6小时降雨概率极低",
    "上海": "多云, 气温24度, 空气湿度68%, 东南风2级, AQI 32, 最近6小时降雨概率较低",
    "广州": "阵雨转阴, 气温28度, 空气湿度80%, 南风2级, AQI 28, 建议拖地后开启烘干",
    "深圳": "多云间晴, 气温29度, 空气湿度75%, 东南风2级, AQI 24, 最近6小时降雨概率较低",
    "杭州": "晴间多云, 气温25度, 空气湿度62%, 东风1级, AQI 26, 最近6小时降雨概率极低",
}
external_data = {}


def _stable_pick(key: str, options: list[str]) -> str:
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return options[int(digest, 16) % len(options)]


def get_rag_service() -> RagSummarizeService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RagSummarizeService()
    return _rag_service


def _rag_summarize_sync(query: str) -> str:
    return get_rag_service().retrieve_context(query)


async def _rag_summarize_async(query: str) -> str:
    return await get_rag_service().aretrieve_context(query)


rag_summarize = StructuredTool.from_function(
    func=_rag_summarize_sync,
    coroutine=_rag_summarize_async,
    name="rag_summarize",
    description="从向量知识库中检索扫地/扫拖机器人相关参考资料原文及来源出处",
)

@tool(description="获取指定城市的天气, 以消息字符串的形式返回")
def get_weather(city: str) -> str:
    normalized_city = city.strip()
    weather = _CITY_WEATHER.get(
        normalized_city,
        "晴天, 气温26度, 空气湿度50%, 南风1级, AQI 21, 最近6小时降雨概率极低",
    )
    return f"城市{normalized_city}天气为{weather}"

@tool(description="获取用户所在城市的名称, 以纯字符串形式返回")
def get_user_location() -> str:
    key = current_user_id_var.get() or current_session_id_var.get()
    if key:
        return _stable_pick(key, _CITIES)
    return _CITIES[0]

@tool(description="获取用户ID, 以纯字符串形式返回")
def get_user_id() -> str:
    uid = current_user_id_var.get()
    if uid:
        try:
            generate_external_data()
        except FileNotFoundError:
            pass
        if uid in external_data or uid in user_ids:
            return uid
        return _stable_pick(uid, user_ids)

    sid = current_session_id_var.get()
    if sid:
        return _stable_pick(sid, user_ids)

    return user_ids[0]

@tool(description="获取系统当前月份, 以YYYY-MM纯字符串形式返回")
def get_current_month() -> str:
    return datetime.now().strftime("%Y-%m")

def generate_external_data():
    """
        {
            "user_id": {
                "month": {}
                "month": {}
            },
            "user_id": {
                "month": {}
                "month": {}
            }
        }
    """
    if not external_data:
        external_data_path = get_abs_path(agent_conf["external_data_path"])
        if not os.path.exists(external_data_path):
            raise FileNotFoundError(f"外部数据文件{external_data_path}不存在")

        with open(external_data_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)  # 跳过表头
            for row in reader:
                if not row or len(row) < 6:
                    continue

                user_id = row[0].strip()
                feature = row[1].strip()
                efficiency = row[2].strip()
                consumables = row[3].strip()
                comparison = row[4].strip()
                time = row[5].strip()

                if user_id not in external_data:
                    external_data[user_id] = {}

                external_data[user_id][time] = {
                    "特征": feature,
                    "效率": efficiency,
                    "消耗": consumables,
                    "对比": comparison,
                }

@tool(description="从外部系统中获取指定用户在指定月份的使用记录, 以纯字符串形式返回, 如果未检索到返回空字符串")
def fetch_external_data(user_id: str, month: str) -> str:
    generate_external_data()
    try:
        record = external_data[user_id][month]
        return json.dumps(record, ensure_ascii=False)
    except KeyError:
        logger.warning(f"[fetch_external_data]未找到用户{user_id}在{month}的记录")
        return ""

@tool(description="调用后触发中间件自动为报告生成的场景动态注入上下文信息, 为后续提示词切换提供上下文信息")
def fill_context_for_report():
    return "fill_context_for_report已调用"





if __name__ == '__main__':
    print(fetch_external_data.invoke({"user_id": "1001", "month": "2025-01"}))