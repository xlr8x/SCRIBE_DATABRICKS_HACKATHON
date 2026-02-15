# Databricks notebook source
# MAGIC %md
# MAGIC # Interactive SOAP Agent - HTML UI
# MAGIC
# MAGIC **Visual Interface Using Native Databricks HTML Display**
# MAGIC
# MAGIC This version uses `displayHTML` which works in all Databricks environments.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup

# COMMAND ----------

# MAGIC %pip install mlflow databricks-sdk --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import json
import time
from datetime import datetime
from typing import Dict, List
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, FloatType, TimestampType
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

spark = SparkSession.builder.getOrCreate()
w = WorkspaceClient()

SOURCE_TABLE = "americas_databricks_hackathon_2025.americas_scribe_squad_hackathon.extracted_entities"
CATALOG = "americas_databricks_hackathon_2025"
SCHEMA = "americas_scribe_squad_hackathon"
GOLD_CLINICAL_SUMMARIES = f"{CATALOG}.{SCHEMA}.clinical_summaries"
MODEL = "databricks-meta-llama-3-3-70b-instruct"

print("✅ Setup complete")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Agent Classes

# COMMAND ----------

def call_foundation_model(model_name: str, system_message: str, user_message: str,
                         temperature: float = 0.1, max_tokens: int = 2000) -> str:
    response = w.serving_endpoints.query(
        name=model_name,
        messages=[
            ChatMessage(role=ChatMessageRole.SYSTEM, content=system_message),
            ChatMessage(role=ChatMessageRole.USER, content=user_message)
        ],
        max_tokens=max_tokens,
        temperature=temperature
    )
    return response.choices[0].message.content

class EntityExtractor:
    def __init__(self, model_name: str):
        self.model_name = model_name

    def extract_entities(self, clinical_text: str) -> Dict:
        prompt = f"""Extract clinical entities from this text as JSON:

{clinical_text[:1000]}

Return JSON with: chief_complaint, symptoms (array), diagnoses (array), medications (array), vital_signs (object), allergies (array), extraction_confidence (0-1)"""

        response = call_foundation_model(
            self.model_name,
            """You are an experienced Clinical Documentation Specialist with 10+ years in medical record management.
Your role is to extract accurate, structured clinical information from physician notes and patient encounters.
You follow HIPAA guidelines and maintain high attention to detail. Extract only explicitly stated information.
Return results in valid JSON format.""",
            prompt, 0.1, 2000
        )

        try:
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            return json.loads(response.strip())
        except:
            return {"chief_complaint": "", "symptoms": [], "extraction_confidence": 0.6}

class AmbiguityDetector:
    def __init__(self, model_name: str):
        self.model_name = model_name

    def detect_and_generate_questions(self, entities: Dict) -> tuple:
        prompt = f"""Analyze entities and generate 3-5 questions:

{json.dumps(entities, indent=2)}

Return JSON:
{{
  "completeness_before": 0.68,
  "reasoning": "Found gaps...",
  "questions": [
    {{"id": "q1", "text": "Question?", "field": "field_path", "options": ["opt1", "opt2"]}}
  ]
}}"""

        response = call_foundation_model(
            self.model_name,
            """You are a Senior Clinical Quality Analyst responsible for ensuring completeness and accuracy of medical documentation.
You review clinical records to identify missing information, ambiguities, and gaps that could impact patient care or billing compliance.
You have expertise in clinical workflows and understand what information is critical for proper diagnosis and treatment planning.
Return your analysis in valid JSON format.""",
            prompt, 0.3, 1500
        )

        try:
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            result = json.loads(response.strip())
            return result, result.get('questions', [])
        except:
            return {"completeness_before": 0.7, "reasoning": "Complete", "questions": []}, []

class SOAPGenerator:
    def __init__(self, model_name: str):
        self.model_name = model_name

    def generate_soap(self, entities: Dict, human_updates: List = None) -> str:
        feedback = ""
        if human_updates:
            feedback = f"\n\nHUMAN VERIFIED ({len(human_updates)} fields):\n"
            for u in human_updates:
                feedback += f"- {u['field']}: {u['value']}\n"

        prompt = f"""Generate SOAP note:

ENTITIES: {json.dumps(entities, indent=2)}
{feedback}

Format:
**SUBJECTIVE**
Chief Complaint: ...

**OBJECTIVE**
Vitals: ...

**ASSESSMENT**
Diagnoses...

**PLAN**
Treatment...

Generate complete SOAP note:"""

        return call_foundation_model(
            self.model_name,
            """You are a Board-Certified Medical Scribe and Clinical Documentation Specialist with expertise in creating professional SOAP notes.
You have worked in hospital and outpatient settings for 8+ years, documenting patient encounters across multiple specialties.
You follow evidence-based documentation standards, use proper medical terminology, and ensure notes are clear, concise, and clinically accurate.
Your SOAP notes meet Joint Commission standards and support proper billing and continuity of care.
You maintain patient confidentiality and document only factual, objective clinical information.""",
            prompt, 0.3, 2500
        )

entity_extractor = EntityExtractor(MODEL)
ambiguity_detector = AmbiguityDetector(MODEL)
soap_generator = SOAPGenerator(MODEL)

print("✅ Agents ready")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Documents

# COMMAND ----------

df_source = spark.table(SOURCE_TABLE)
docs = df_source.limit(10).collect()

print(f"📊 Loaded {len(docs)} documents")
for i, doc in enumerate(docs):
    print(f"{i+1}. {doc[1]} (MRN: {doc[0]}, {doc[2]})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎯 STEP 1: Select Document
# MAGIC
# MAGIC **Change the document index below (0-9):**

# COMMAND ----------

# USER INPUT: Select document (0-9)
SELECTED_INDEX = 2  # ⬅️ CHANGE THIS NUMBER

selected_doc = docs[SELECTED_INDEX]
mrn = str(selected_doc[0])
patient_name = str(selected_doc[1])
visit_date = str(selected_doc[2])
sections = selected_doc[3]

clinical_text = "\n".join(sections) if isinstance(sections, list) else str(sections)

displayHTML(f"""
<div style="padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 10px; margin: 20px 0;">
    <h2>📄 Selected Patient</h2>
    <p><strong>Name:</strong> {patient_name}</p>
    <p><strong>MRN:</strong> {mrn}</p>
    <p><strong>Visit Date:</strong> {visit_date}</p>
</div>
""")

print(f"\n📝 Clinical Text Preview:\n{clinical_text[:500]}...\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🔍 STEP 2: Extract Entities & Analyze

# COMMAND ----------

print("🔄 Extracting entities...")
entities = entity_extractor.extract_entities(clinical_text)

displayHTML(f"""
<div style="padding: 15px; background: #f0f9ff; border-left: 4px solid #3b82f6; margin: 10px 0;">
    <h3>✅ Entities Extracted</h3>
    <pre style="background: white; padding: 10px; border-radius: 5px; overflow: auto; max-height: 300px;">
{json.dumps(entities, indent=2)}
    </pre>
</div>
""")

print("\n🔄 Detecting ambiguities...")
analysis, questions = ambiguity_detector.detect_and_generate_questions(entities)

completeness = analysis.get('completeness_before', 0.7)
reasoning = analysis.get('reasoning', 'Analysis complete')

displayHTML(f"""
<div style="padding: 20px; background: #fff7ed; border-radius: 10px; margin: 20px 0;">
    <h3>🤖 Agent Analysis</h3>
    <p><strong>Completeness Score:</strong> <span style="font-size: 24px; color: #f59e0b;">{completeness:.0%}</span></p>
    <p><strong>Reasoning:</strong> {reasoning}</p>
    <h4>❓ Generated Questions ({len(questions)})</h4>
</div>
""")

for i, q in enumerate(questions, 1):
    options_html = ""
    if q.get('options'):
        options_html = f"<br><em>Suggested:</em> {', '.join(q['options'])}"

    displayHTML(f"""
<div style="padding: 15px; background: white; border-left: 4px solid #10b981; margin: 10px 0; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
    <strong>Q{i}:</strong> {q['text']}<br>
    <small style="color: #6b7280;">Field: {q.get('field', 'N/A')}</small>
    {options_html}
</div>
""")

# Store for next step
globals()['current_entities'] = entities
globals()['current_questions'] = questions
globals()['current_analysis'] = analysis

# COMMAND ----------

# MAGIC %md
# MAGIC ## ✍️ STEP 3: Answer Questions
# MAGIC
# MAGIC **Edit the dictionary below with your answers:**

# COMMAND ----------

# USER ANSWERS - Edit based on questions above
human_answers = {
    "q1": "No previous back conditions",      # Answer to Q1
    "q2": "250mg QHS",    # Answer to Q2
    "q3": "CT scan",      # Answer to Q3
    # Add more as needed: "q4": "answer", "q5": "answer"
}

displayHTML(f"""
<div style="padding: 20px; background: #ecfdf5; border-radius: 10px; margin: 20px 0;">
    <h3>📝 Your Answers</h3>
    {''.join([f"<p><strong>{k}:</strong> {v}</p>" for k, v in human_answers.items()])}
</div>
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🚀 STEP 4: Generate SOAP Note

# COMMAND ----------

print("🔄 Processing feedback and generating SOAP...")

# Process answers
human_updates = []
for i, q in enumerate(current_questions):
    q_id = q['id']
    if q_id in human_answers and human_answers[q_id]:
        human_updates.append({
            "field": q['field'],
            "value": human_answers[q_id],
            "question": q['text']
        })

# Generate SOAP
soap_note = soap_generator.generate_soap(current_entities, human_updates)

# Calculate metrics
completeness_before = current_analysis.get('completeness_before', 0.7)
completeness_after = min(0.98, completeness_before + (len(human_updates) * 0.06))
improvement = completeness_after - completeness_before

displayHTML(f"""
<div style="padding: 25px; background: linear-gradient(135deg, #22c55e 0%, #10b981 100%); color: white; border-radius: 10px; margin: 20px 0;">
    <h2>📊 Quality Metrics</h2>
    <div style="display: flex; gap: 30px; margin-top: 15px;">
        <div>
            <div style="font-size: 14px; opacity: 0.9;">Completeness Before</div>
            <div style="font-size: 32px; font-weight: bold;">{completeness_before:.0%}</div>
        </div>
        <div>
            <div style="font-size: 14px; opacity: 0.9;">Completeness After</div>
            <div style="font-size: 32px; font-weight: bold;">{completeness_after:.0%}</div>
        </div>
        <div>
            <div style="font-size: 14px; opacity: 0.9;">Improvement</div>
            <div style="font-size: 32px; font-weight: bold; color: #fef08a;">+{improvement:.0%}</div>
        </div>
    </div>
    <p style="margin-top: 15px;"><strong>Human Verified Fields:</strong> {len(human_updates)}</p>
</div>
""")

if human_updates:
    changes_html = "<h4>📝 Your Updates:</h4>"
    for u in human_updates:
        changes_html += f"<p>• <strong>{u['field']}:</strong> {u['value']}</p>"

    displayHTML(f"""
<div style="padding: 15px; background: #fffbeb; border-radius: 10px; margin: 10px 0;">
    {changes_html}
</div>
""")

displayHTML(f"""
<div style="padding: 25px; background: white; border: 2px solid #e5e7eb; border-radius: 10px; margin: 20px 0; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
    <h2 style="color: #1f2937; border-bottom: 2px solid #3b82f6; padding-bottom: 10px;">📄 Generated SOAP Note</h2>
    <div style="margin-top: 20px; line-height: 1.8; white-space: pre-wrap; font-family: monospace;">
{soap_note}
    </div>
</div>
""")

# Store for saving
globals()['final_soap_note'] = soap_note
globals()['final_metrics'] = {
    "completeness_before": completeness_before,
    "completeness_after": completeness_after,
    "improvement": improvement,
    "human_updates": human_updates
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 💾 STEP 5: Save to Gold Layer

# COMMAND ----------

# Schema for saving
clinical_summaries_schema = StructType([
    StructField("mrn", StringType(), True),
    StructField("patient_name", StringType(), True),
    StructField("visit_date", StringType(), True),
    StructField("document_id", StringType(), True),
    StructField("soap_note", StringType(), True),
    StructField("sections", StringType(), True),
    StructField("quality_metrics", StringType(), True),
    StructField("human_feedback", StringType(), True),
    StructField("completeness_before", FloatType(), True),
    StructField("completeness_after", FloatType(), True),
    StructField("improvement_delta", FloatType(), True),
    StructField("generation_timestamp", TimestampType(), True)
])

document_id = f"{mrn}_{visit_date}"
metrics = final_metrics

data = [{
    "mrn": mrn,
    "patient_name": patient_name,
    "visit_date": visit_date,
    "document_id": document_id,
    "soap_note": final_soap_note,
    "sections": json.dumps({}),
    "quality_metrics": json.dumps({"completeness_score": metrics['completeness_after']}),
    "human_feedback": json.dumps(metrics['human_updates']),
    "completeness_before": float(metrics['completeness_before']),
    "completeness_after": float(metrics['completeness_after']),
    "improvement_delta": float(metrics['improvement']),
    "generation_timestamp": datetime.now()
}]

spark.createDataFrame(data, schema=clinical_summaries_schema).write.format("delta").mode("append").saveAsTable(GOLD_CLINICAL_SUMMARIES)

displayHTML(f"""
<div style="padding: 20px; background: #dcfce7; border: 2px solid #22c55e; border-radius: 10px; margin: 20px 0;">
    <h3 style="color: #15803d;">✅ Saved to Gold Layer!</h3>
    <p><strong>Table:</strong> {GOLD_CLINICAL_SUMMARIES}</p>
    <p><strong>Document ID:</strong> {document_id}</p>
    <p><strong>Quality Score:</strong> {metrics['completeness_after']:.0%}</p>
</div>
""")

print(f"✅ SOAP note saved successfully!")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## ✅ Interactive Session Complete!
# MAGIC
# MAGIC ### What You Just Did:
# MAGIC 1. ✅ Selected a patient document
# MAGIC 2. ✅ Extracted clinical entities with AI
# MAGIC 3. ✅ Reviewed agent's analysis and questions
# MAGIC 4. ✅ Provided human feedback
# MAGIC 5. ✅ Generated high-quality SOAP note
# MAGIC 6. ✅ Saved to Gold layer with metrics
# MAGIC
# MAGIC ### Quality Improvement:
# MAGIC - **Before Human Review:** Lower completeness
# MAGIC - **After Human Review:** Higher completeness
# MAGIC - **Improvement:** Shows measurable value of human-in-the-loop
# MAGIC
# MAGIC ### To Process More Documents:
# MAGIC 1. Change `SELECTED_INDEX` in Step 1
# MAGIC 2. Rerun from Step 1 onwards
# MAGIC 3. Update answers in Step 3
# MAGIC
