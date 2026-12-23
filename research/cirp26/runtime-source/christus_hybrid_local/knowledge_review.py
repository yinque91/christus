"""A non-destructive review projection for general-knowledge extractions."""
import re

TOPIC = "用户报告作为认知线索的适用条件"
REVIEW = {
    "主观性：反映个体的内部心理状态、信念或感知，而非外部客观事实的直接映射": ("candidate", "主体陈述的性质，保留为模型先验"),
    "意向性：报告通常包含使用者的意图或目的，旨在传达某种判断": ("candidate", "一般倾向，不能据此断定具体人的意图"),
    "可证伪性：报告的内容可以通过独立于该用户的外部观察或实验进行验证或证伪": ("hold", "并非所有主观报告均可独立验证"),
    "与“客观事实”的关系：对立或包含关系": ("hold", "方向与语义不明确"),
    "用户报告不等于客观事实，但可能是事实的表征": ("candidate", "适用边界，保留为模型先验"),
}


def review_general(item):
    if item["provenance"] != "model_prior":
        return item
    attributes=[]
    reviews=[]
    for raw in item["attributes"]:
        clean=re.sub(r"^\s*(?:\d+[.)]|[-*+]\s+)\s*", "", raw).replace("**","").strip()
        state,reason=("hold","尚未审查")
        if item["name"]==TOPIC:
            state,reason=REVIEW.get(clean,("hold","定义片段混入属性，且充分证据条件不明"))
        elif len(clean) >= 8 and "：" in clean:
            state,reason=("candidate","结构化的一般知识属性，来源为 model_prior")
        reviews.append(dict(raw=raw,clean=clean,status=state,reason=reason,source="model_prior"))
        if state=="candidate":
            attributes.append(clean)
    # Keep every historical row and its own evidence; a generic extraction label
    # gives neither a supporting passage nor a reliable subject/object binding.
    accepted=[]
    held=[]
    for rel in item["relations"]:
        if rel.get("evidence") and rel.get("evidence") != "model prior explanation":
            accepted.append(rel)
            continue
        if rel["status"] in ("model_inferred", "pending_review") and (
                rel["source"] == "model_prior"
                or rel["evidence"] == "model prior explanation"
                or rel["status"] == "pending_review"):
            held.append(dict(rel,review_status="hold",review_reason="模型抽取尚无方向和证据复核"))
        else:
            accepted.append(rel)
    item.update(raw_summary=item["summary"],summary="；".join(attributes) or "模型先验，抽取项待复核",
                attributes=attributes,relations=accepted,
                extraction_review=dict(attributes=reviews,held_relations=held))
    return item
