"""Operational telemetry and hybrid-experiment preparation (Milestone 7D).

Builds on the existing provider layer (``src.llm``): a transparent
``InstrumentedProvider`` wrapper records every attempt made through the
unchanged ``call_with_retries``. Provides the telemetry and annotation schemas,
the pilot specification (with an execution gate), the quality / operational /
hybrid feature families with their leakage audit, and a mock run that only
validates the plumbing. No real LLM or paid API is called in this milestone;
every mock record is marked ``simulated``.
"""
