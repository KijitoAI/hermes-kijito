"""Kijito's config panel in the Hermes dashboard and Desktop; values land in $HERMES_HOME/kijito/config.json.
The API key is a secret field: it is stored in the profile's .env as KIJITO_API_KEY, never in this file."""

from plugins.memory.config_schema import (
    KIND_BOOL,
    KIND_JSON,
    KIND_NUMBER,
    KIND_SECRET,
    KIND_TEXT,
    ProviderConfigSchema,
    ProviderField,
)

CONFIG_SCHEMA = ProviderConfigSchema(
    name="kijito",
    label="Kijito",
    docs_url="https://github.com/KijitoAI/hermes-kijito#configuration",
    fields=(
        ProviderField(
            key="api_key",
            label="API key",
            kind=KIND_SECRET,
            env_key="KIJITO_API_KEY",
            placeholder="Set by `hermes memory setup kijito`",
            description="Setup signs the agent up and saves the key here; you never copy one.",
            inline=True,
        ),
        ProviderField(key="persona", label="Persona", kind=KIND_TEXT, placeholder="the profile name",
                      description="The name this agent's memories are filed under.", inline=True),
        ProviderField(key="auto_recall", label="Recall before each turn", kind=KIND_BOOL, default="true", inline=True),
        ProviderField(key="auto_capture", label="Save explicit 'remember that' requests", kind=KIND_BOOL, default="false",
                      description="Off by default. Never saves raw transcripts.", inline=True),
        ProviderField(key="owner_ids", label="Owner ids on messaging platforms", kind=KIND_JSON,
                      placeholder='["telegram:123456789"]',
                      description="Who owns this agent on each chat platform. Until set, chats there cannot use Kijito.",
                      group="Access"),
        ProviderField(key="recall_in_shared_conversations", label="Read memory in group chats", kind=KIND_BOOL,
                      default="false", description="Writes never happen in group chats.", group="Access"),
        ProviderField(key="allow_unknown_audience", label="Allow when Hermes cannot tell who is asking",
                      kind=KIND_BOOL, default="false", group="Access"),
        ProviderField(key="top_k", label="Memories per turn", kind=KIND_NUMBER, placeholder="5",
                      description="1 to 20.", group="Recall"),
        ProviderField(key="max_inject_chars", label="Recall budget (characters)", kind=KIND_NUMBER,
                      placeholder="1500", group="Recall"),
        ProviderField(key="recall_timeout_ms", label="Recall timeout (ms)", kind=KIND_NUMBER, placeholder="2500",
                      description="The turn goes ahead without memory past this.", group="Recall"),
        ProviderField(key="startup_on_session_start", label="Catch up on each new session", kind=KIND_BOOL,
                      default="true", group="Recall"),
        ProviderField(key="base_url", label="API base URL", kind=KIND_TEXT, placeholder="https://api.kijito.ai",
                      group="Advanced"),
    ),
)
