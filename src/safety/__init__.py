"""Safety-critical validators shared by offline indexing and online agent.

Centralised so the safety-critical chain (offline extraction → hard filter →
online leak detection) uses one canonical vocabulary. Any new validator
(prompt injection, dietary conflicts) belongs here too.
"""
