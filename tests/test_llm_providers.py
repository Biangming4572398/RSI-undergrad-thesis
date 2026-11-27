"""Check API routing with test keys and responses. No network calls are made."""

import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy  # Keep native modules loaded outside temporary sys.modules patches.


ROOT = Path(__file__).resolve().parents[1]
KEYS = {
    "OPENAI_API_KEY": "test-openai",
    "DEEPSEEK_API_KEY_1": "test-deepseek",
    "DEEPSEEK_API_KEY_2": "test-router",
    "OPENROUTER_API_KEY": "test-legacy-router",
    "OPENAI_BASE_URL": "https://wrong-provider.invalid",
}
ROUTES = [
    ("deepseek-flash", "test-deepseek", "https://api.deepseek.com"),
    ("deepseek/deepseek-v4.1-flash-1017", "test-router", "https://openrouter.ai/api/v1"),
    ("gpt-4o", "test-openai", "https://api.openai.com/v1"),
    ("openai/gpt-4o", "test-openai", "https://api.openai.com/v1"),
]
FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "action",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "best_action": {"type": "integer", "minimum": 1, "maximum": 3},
                "options": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["best_action", "options"],
            "additionalProperties": False,
        },
    },
}


def module(name, **attributes):
    result = ModuleType(name)
    result.__dict__.update(attributes)
    return result


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: result}):
        spec.loader.exec_module(result)
    return result


def response(content='{"best_action": 1, "options": ["look"]}', logprobs=True):
    token = SimpleNamespace(token="1", logprob=-0.1, top_logprobs=[SimpleNamespace(token="2", logprob=-1.0)])
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content),
        logprobs=SimpleNamespace(content=[token]) if logprobs else None,
    )])


class ProviderTestCase(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, KEYS, clear=True))
        self.load_dotenv = Mock()
        self.stack.enter_context(patch.dict(sys.modules, {
            "dotenv": module("dotenv", load_dotenv=self.load_dotenv),
        }))
        self.providers = load("test_providers", "llm_providers.py")
        self.stack.enter_context(patch.dict(sys.modules, {"llm_providers": self.providers}))


class ProviderTests(ProviderTestCase):
    def test_keys_stay_paired_with_endpoints(self):
        before = dict(os.environ)
        for model, key, url in ROUTES:
            with self.subTest(model=model):
                config = self.providers.get_client_kwargs(model)
                self.assertEqual(config["api_key"], key)
                self.assertEqual(config["base_url"], url)
        self.assertEqual(dict(os.environ), before)
        self.assertFalse(self.load_dotenv.call_args.kwargs.get("override", False))

    def test_missing_key_does_not_use_another_provider(self):
        for model, variable in [(ROUTES[0][0], "DEEPSEEK_API_KEY_1"),
                                (ROUTES[1][0], "DEEPSEEK_API_KEY_2"),
                                ("gpt-4o", "OPENAI_API_KEY")]:
            with self.subTest(model=model), patch.dict(os.environ, {variable: ""}):
                with self.assertRaisesRegex(ValueError, variable):
                    self.providers.get_client_kwargs(model)

    def test_legacy_router_key_remains_available_for_other_models(self):
        model = "google/gemini-2.5-flash"
        self.assertEqual(self.providers.get_client_kwargs(model)["api_key"], "test-router")
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY_2": ""}):
            self.assertEqual(self.providers.get_client_kwargs(model)["api_key"], "test-legacy-router")

    def test_official_json_mode_keeps_schema_and_logprob_request(self):
        params = {"model": "deepseek-flash", "messages": [{"role": "user", "content": "Pick an action."}],
                  "response_format": FORMAT, "logprobs": True, "top_logprobs": 3,
                  "extra_body": {"user": "test"}}
        before = copy.deepcopy(params)
        actual = self.providers.prepare_chat_params(params)
        self.assertEqual(actual["response_format"], {"type": "json_object"})
        self.assertIn("best_action", json.dumps(actual["messages"]))
        self.assertEqual(actual["extra_body"]["thinking"], {"type": "disabled"})
        self.assertEqual(actual["extra_body"]["user"], "test")
        self.assertTrue(actual["logprobs"])
        self.assertEqual(actual["top_logprobs"], 3)
        self.assertEqual(params, before)

    def test_router_requires_parameters_and_keeps_provider_choice(self):
        params = {"model": ROUTES[1][0], "messages": [], "response_format": FORMAT,
                  "extra_body": {"provider": {"only": ["test-provider"]}, "user": "test"}}
        before = copy.deepcopy(params)
        actual = self.providers.prepare_chat_params(params)
        self.assertTrue(actual["extra_body"]["provider"]["require_parameters"])
        self.assertEqual(actual["extra_body"]["provider"]["only"], ["test-provider"])
        self.assertEqual(actual["extra_body"]["reasoning"], {"enabled": False})
        self.assertEqual(actual["extra_body"]["user"], "test")
        self.assertEqual(actual["response_format"], FORMAT)
        self.assertEqual(params, before)

    def test_openai_prefix_is_removed_from_api_model(self):
        actual = self.providers.prepare_chat_params({"model": "openai/gpt-4o", "messages": []})
        self.assertEqual(actual["model"], "gpt-4o")
        self.assertTrue(self.providers.is_openai_model("openai/gpt-4o"))
        self.assertFalse(self.providers.is_openai_model("deepseek-flash"))

    def test_huggingface_name_is_not_an_official_deepseek_model(self):
        model = "deepseek-ai/DeepSeek-V3"
        self.assertFalse(self.providers.is_official_deepseek_model(model))
        self.assertEqual(self.providers.get_client_kwargs(model), {
            "api_key": "test-router", "base_url": "https://openrouter.ai/api/v1",
        })
        params = {"model": model, "messages": [], "response_format": FORMAT}
        self.assertEqual(self.providers.prepare_chat_params(params), params)

    def test_official_schema_validation_rejects_bad_actions(self):
        self.providers.validate_chat_response(response(), FORMAT, "deepseek-flash")
        for content in ["not JSON", "{}", '{"best_action": 9, "options": []}',
                        '{"best_action": 1, "options": [42]}']:
            with self.subTest(content=content), self.assertRaises(ValueError):
                self.providers.validate_chat_response(response(content), FORMAT, "deepseek-flash")

    def test_required_logprobs_cannot_be_silently_omitted(self):
        self.providers.validate_chat_response(response(), None, ROUTES[1][0], top_logprobs=3)
        with self.assertRaises(ValueError):
            self.providers.validate_chat_response(response(logprobs=False), None, ROUTES[1][0], top_logprobs=3)
        missing_alternatives = response()
        missing_alternatives.choices[0].logprobs.content[0].top_logprobs = []
        with self.assertRaises(ValueError):
            self.providers.validate_chat_response(missing_alternatives, None, ROUTES[1][0], top_logprobs=3)
        self.providers.validate_chat_response(response(logprobs=False), None, ROUTES[1][0])


class ApiHelperTests(ProviderTestCase):
    HELPERS = ["Jericho/src/openai_helpers.py", "WebArena/memory_agents/utils/openai_helpers.py"]

    def setUp(self):
        super().setUp()
        self.constructor = Mock()
        api = module("openai", OpenAI=self.constructor, ChatCompletion=object)
        for name in ["RateLimitError", "APIError", "OpenAIError", "BadRequestError"]:
            setattr(api, name, type(name, (Exception,), {}))
        encoding = SimpleNamespace(encode=lambda text: list(text), decode=lambda tokens: "".join(tokens))
        self.stack.enter_context(patch.dict(sys.modules, {
            "openai": api,
            "tiktoken": module("tiktoken", get_encoding=lambda _: encoding),
        }))
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def helper(self, path):
        helper = load("test_api_helper", path)
        if hasattr(helper, "save_prompts"):
            helper.save_prompts = Mock()
        return helper

    def test_both_chat_helpers_use_the_selected_key_and_model(self):
        for path in self.HELPERS:
            helper = self.helper(path)
            for model, key, url in ROUTES:
                with self.subTest(path=path, model=model):
                    self.constructor.reset_mock()
                    self.constructor.return_value.chat.completions.create.return_value = response()
                    helper.chat_completion_with_retries(model, "Return JSON.", "Pick.",
                                                       top_logprobs=3, response_format=FORMAT)
                    self.constructor.assert_called_once_with(api_key=key, base_url=url)
                    params = self.constructor.return_value.chat.completions.create.call_args.kwargs
                    self.assertEqual(params["model"], model.removeprefix("openai/"))
                    self.assertEqual(params["top_logprobs"], 3)
                    self.assertTrue(params["logprobs"])
                    self.assertEqual(os.environ["OPENAI_API_KEY"], "test-openai")

    def test_both_helpers_retry_when_required_logprobs_are_missing(self):
        for path in self.HELPERS:
            with self.subTest(path=path):
                helper = self.helper(path)
                create = self.constructor.return_value.chat.completions.create
                create.reset_mock()
                good = response()
                create.side_effect = [response(logprobs=False), good]
                actual = helper.chat_completion_with_retries(ROUTES[1][0], "Return JSON.", "Pick.",
                                                             max_retries=2, retry_interval_sec=0, top_logprobs=3)
                self.assertIs(actual, good)
                self.assertEqual(create.call_count, 2)
                create.side_effect = None

    def test_embeddings_use_only_the_openai_key(self):
        for path in self.HELPERS:
            with self.subTest(path=path):
                helper = self.helper(path)
                self.constructor.reset_mock()
                self.constructor.return_value.embeddings.create.return_value = SimpleNamespace(
                    data=[SimpleNamespace(embedding=[3.0, 4.0])])
                actual = helper.get_embedding_with_retries("a state")
                self.constructor.assert_called_once_with(api_key="test-openai", base_url="https://api.openai.com/v1")
                self.assertAlmostEqual(actual[0], 0.6)
                self.assertAlmostEqual(actual[1], 0.8)

    def test_official_helpers_retry_invalid_schema(self):
        for path in self.HELPERS:
            with self.subTest(path=path):
                helper = self.helper(path)
                create = self.constructor.return_value.chat.completions.create
                create.reset_mock()
                good = response()
                create.side_effect = [response("{}"), good]
                actual = helper.chat_completion_with_retries("deepseek-flash", "Return JSON.", "Pick.",
                                                             max_retries=2, retry_interval_sec=0,
                                                             response_format=FORMAT)
                self.assertIs(actual, good)
                self.assertEqual(create.call_count, 2)
                create.side_effect = None

    def test_evaluator_clients_use_the_same_key_mapping(self):
        self.stack.enter_context(patch.dict(sys.modules, {
            "PIL": module("PIL", Image=SimpleNamespace(Image=object)),
        }))
        clients = load("test_eval_clients", "WebArena/autoeval/clients.py")
        for model, key, url in ROUTES:
            with self.subTest(model=model):
                self.constructor.reset_mock()
                self.constructor.return_value.chat.completions.create.return_value = response()
                client = clients.LM_Client(model)
                client.one_step_chat("Return JSON.", json_mode=True)
                self.constructor.assert_called_once_with(api_key=key, base_url=url)
                params = self.constructor.return_value.chat.completions.create.call_args.kwargs
                self.assertEqual(params["model"], model.removeprefix("openai/"))
                self.assertEqual(params["response_format"], {"type": "json_object"})

    def test_evaluator_helper_uses_the_same_key_mapping(self):
        self.stack.enter_context(patch.dict(sys.modules, {
            "requests": module("requests"),
            "playwright": module("playwright"),
            "playwright.sync_api": module("playwright.sync_api", CDPSession=object, Page=object),
        }))
        helper = load("test_eval_helpers", "WebArena/autoeval/helper_functions.py")
        for model, key, url in ROUTES:
            with self.subTest(model=model):
                self.constructor.reset_mock()
                self.constructor.return_value.chat.completions.create.return_value = response()
                helper.generate_from_openai_chat_completion(model, [{"role": "user", "content": "Score this action."}])
                self.constructor.assert_called_once_with(api_key=key, base_url=url)
                params = self.constructor.return_value.chat.completions.create.call_args.kwargs
                self.assertEqual(params["model"], model.removeprefix("openai/"))

    def test_chat_model_factory_keeps_api_and_huggingface_routes_separate(self):
        remote = Mock()
        stubs = {}
        for name, attributes in {
            "huggingface_hub": {"InferenceClient": Mock()},
            "langchain.callbacks.manager": {"CallbackManagerForLLMRun": object},
            "langchain.chat_models.base": {"SimpleChatModel": object},
            "langchain.schema": {name: object for name in ["AIMessage", "BaseMessage", "HumanMessage", "SystemMessage"]},
            "langchain_community.llms": {"HuggingFaceHub": Mock(), "HuggingFacePipeline": Mock()},
            "langchain_openai": {"ChatOpenAI": remote},
            "pydantic": {"Field": lambda **kwargs: None},
            "transformers": {"AutoTokenizer": Mock(), "GPT2TokenizerFast": object, "pipeline": Mock()},
            "test_chat.prompt_templates": {"PromptTemplate": object, "get_prompt_template": Mock()},
        }.items():
            parts = name.split(".")
            for end in range(1, len(parts)):
                parent = ".".join(parts[:end])
                stubs.setdefault(parent, module(parent, __path__=[]))
            stubs[name] = module(name, **attributes)
        with patch.dict(sys.modules, stubs):
            factory = load("test_chat.chat_api", "WebArena/memory_agents/utils/chat_api.py")
        with patch.object(factory, "HuggingFaceChatModel", side_effect=AssertionError("Local inference was selected")):
            for model, key, url in ROUTES:
                for limit in (None, 128):
                    with self.subTest(model=model, max_new_tokens=limit):
                        remote.reset_mock()
                        actual = factory.ChatModelArgs(model_name=model, max_new_tokens=limit).make_chat_model()
                        self.assertIs(actual, remote.return_value)
                        params = remote.call_args.kwargs
                        self.assertEqual(params["api_key"], key)
                        self.assertEqual(params["base_url"], url)
                        self.assertEqual(params["model"], model.removeprefix("openai/"))
                        self.assertNotIn("max_completion_tokens", params)
                        if model.startswith(("deepseek-", "deepseek/")):
                            self.assertNotIn("max_tokens", params)
                            if limit is None:
                                self.assertNotIn("max_tokens", params["extra_body"])
                            else:
                                self.assertEqual(params["extra_body"]["max_tokens"], limit)
                        else:
                            self.assertEqual(params["max_tokens"], limit)
        remote.reset_mock()
        with patch.object(factory, "HuggingFaceChatModel") as huggingface:
            actual = factory.ChatModelArgs(model_name="deepseek-ai/DeepSeek-V3").make_chat_model()
            self.assertIs(actual, huggingface.return_value)
            self.assertEqual(huggingface.call_args.kwargs["model_name"], "deepseek-ai/DeepSeek-V3")
            remote.assert_not_called()


if __name__ == "__main__":
    unittest.main()
