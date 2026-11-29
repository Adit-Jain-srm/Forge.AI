from pathlib import Path

from forgeai.tools import ToolContext, run_tool, select_tools


def test_calculator_is_safe_and_exact():
    ctx = ToolContext()
    assert run_tool("calculator", ctx, {"expression": "3 * 420.00 + 95.5"}).endswith("= 1355.5")
    assert run_tool("calculator", ctx, {"expression": "4 x 1,180"}).endswith("= 4720")
    assert run_tool("calculator", ctx, {"expression": "__import__('os').system('dir')"}).startswith("ERROR")
    assert run_tool("calculator", ctx, {"expression": "9 ** 999"}).startswith("ERROR")
    assert run_tool("calculator", ctx, {"expression": "1/0"}).startswith("ERROR")


def test_csv_lookup_prefers_best_match(corpus: Path):
    ctx = ToolContext(csv_paths=[corpus / "catalogue.csv"])
    out = run_tool("csv_lookup", ctx, {"query": "SP-2101"})
    assert "Fuel injector" in out and "SP-1001" not in out
    assert run_tool("csv_lookup", ToolContext(), {"query": "x"}).startswith("ERROR")


def test_bad_tool_arguments_do_not_raise():
    assert run_tool("calculator", ToolContext(), {"nonsense": 1, "expression": "2+2"}).endswith("= 4")


def test_hr_brief_gets_no_tools():
    brief = "Assistant that answers HR policy questions for shore staff: leave, remote work, expenses, code of conduct."
    assert select_tools(brief, "HR policy") == {}


def test_spares_brief_gets_csv_and_calculator_but_not_weather():
    brief = (
        "Ship-spares procurement assistant: look up parts in our catalogue CSV, summarise supplier lead times, "
        "help with simple quantity x unit-price calculations."
    )
    tools = select_tools(brief, "procurement", has_tables=True)
    assert set(tools) == {"csv_lookup", "calculator"}


def test_negated_cue_is_ignored():
    assert "weather" not in select_tools("Port operations FAQ. Do not provide weather forecasts.")
