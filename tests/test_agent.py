from agent import route_after_model, handle_limit, FALLBACK_MESSAGE

def test_text_only_goes_to_end():
    state = {
        "messages": [{"role": "assistant", "content": "Hello!"}],
        "model_calls": 1,
    }
    assert route_after_model(state) == "end"

def test_one_tool_request_to_execute_tools():
    state = {
            "messages": [{"role": "assistant", "content": "", "tool_calls": ["call_tool"]}],
            "model_calls": 0,
        }
    assert route_after_model(state) == "execute_tools"

def test_three_tool_request_to_execute_tools():
    state = {
            "messages": [{"role": "assistant", "content": "Hello!"},
                         {"tool_calls": ["call_tool1","call_tool2","call_tool3"], "content": "Hello!"}],
            "model_calls": 0,
        }
    assert route_after_model(state) == "execute_tools"

def test_empty_tool_request_to_end():
    state = {
            "messages": [{"role": "assistant", "content": "Hello!"},
                         {"tool_calls": [], "content": "Hello!"}],
            "model_calls": 0,
        }
    assert route_after_model(state) == "end"

def test_tool_request_before_limit():
    state = {
            "messages": [{"role": "assistant", "content": "", "tool_calls": ["call_tool"]}],
            "model_calls": 4,
            }
    assert route_after_model(state) == "execute_tools"

def test_text_answer_at_limit():
    state = {
            "messages": [{"role": "assistant", "content": "text"}],
            "model_calls": 5,
            }
    assert route_after_model(state) == "end"

def test_tool_request_at_limit():
    state = {
            "messages": [{"role": "assistant", "content": "", "tool_calls": ["call_tool"]}],
            "model_calls": 5,
            }
    assert route_after_model(state) == "handle_limit"

def test_handle_limit_adds_fallback():
    state = {
                "messages": [
                    {"role": "system", "content": "You are a customer support agent."},
                    {"role": "user", "content": "Where is my order?"},
                    {"role": "assistant", "content": "", "tool_calls": ["call_tool"]}],
                "model_calls": 5,}
    out_state = handle_limit(state)
    # The fallback replaces the tool request
    assert len(out_state["messages"]) == 3
    assert out_state["messages"][:2] == state["messages"][:2]
    assert out_state["messages"][-1] == {"role": "assistant", "content": FALLBACK_MESSAGE}
    assert out_state["model_calls"] == 5

    # The original state is unchanged
    assert len(state["messages"]) == 3
    assert "tool_calls" in state["messages"][-1]
