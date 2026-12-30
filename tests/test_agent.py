from agent import route_after_model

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