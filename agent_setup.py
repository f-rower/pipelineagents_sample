import os
from typing import Optional, Union
from pydantic import BaseModel

from memory_agent import MemoryAgent
from utils import generate_prompt
from LLM_config import llm_config, llm_CDA_config

from autogen.agentchat.assistant_agent import AssistantAgent
from autogen.agentchat.user_proxy_agent import UserProxyAgent

print(os.getcwd())

# Define the Component model for structured output
class Component(BaseModel):
    AWS_NAME: Optional[str] = ""
    pros: Optional[str] = ""
    cons: Optional[str] = ""
    design: Optional[str] = ""
    details: Optional[str] = ""

# Define the ComponentsMemory model for structured output
class ComponentsMemory(BaseModel):
    Aim: Optional[str] = ""
    Platform: Optional[str] = ""
    Components: Optional[Union[list[Component], Component]] = [Component()]
    # output: str|None = ""

def create_agents(llm_config=llm_config, llm_CDA_config=llm_CDA_config):
    
    """Create and return all agents with their configurations"""

    DEA = MemoryAgent(
        name="DataEngineerAgent",
        description=generate_prompt("prompts/agents/data-engineer.prompt"),
        system_message=generate_prompt("prompts/agents/data-engineer.prompt"),
        structured_output=ComponentsMemory,
        llm_config=llm_config,
        code_execution_config=False,
        max_consecutive_auto_reply=10,
        human_input_mode="TERMINATE",
        default_auto_reply="Data engineer Agent has finished its conversation. ",
        function_map=None,  # No registered functions, by default it is None.
    )

    IA = MemoryAgent(
        name="InfrustructureAgent",
        description=generate_prompt("prompts/agents/infrastructure.prompt"),
        system_message=generate_prompt("prompts/agents/infrastructure.prompt"),
        structured_output=ComponentsMemory,
        llm_config=llm_config,
        code_execution_config=False,
        max_consecutive_auto_reply=10,
        human_input_mode="TERMINATE",
        default_auto_reply="Infrustructure Agent has finished its conversation. ",
        function_map=None,  # No registered functions, by default it is None.
    )


    MLA = MemoryAgent(
        name="MachineLearningEngineerAgent",
        description=generate_prompt("prompts/agents/machine-learning.prompt"),
        system_message=generate_prompt("prompts/agents/machine-learning.prompt"),
        structured_output=ComponentsMemory,
        llm_config=llm_config,
        code_execution_config=False,
        max_consecutive_auto_reply=10,
        human_input_mode="TERMINATE",
        default_auto_reply="Machine learning Agent has finished its conversation. ",
        function_map=None,  # No registered functions, by default it is None.
    )

    BOA = MemoryAgent(
        name="BusinessObjectiveAgent",
        description=generate_prompt("prompts/agents/business-objective.prompt"),
        system_message=generate_prompt("prompts/agents/business-objective.prompt"),
        structured_output=ComponentsMemory,
        llm_config=llm_config,
        code_execution_config=False,
        max_consecutive_auto_reply=10,
        human_input_mode="TERMINATE",
        default_auto_reply="Business Objective Agent has finished its conversation. ",
        function_map=None,  # No registered functions, by default it is None.
    )


    class CDMemory(BaseModel):
        PROPOSAL_COUNT: int | None = 0
        DISCUSSION_ROUND: int | None = 0
        CONCENSUS_COUNT: int | None = 0
        final_output_obtained: bool | None = False


    CDA = MemoryAgent(
        name="ConversationDelegationAgent",
        description=generate_prompt("prompts/agents/conversation-delegation.prompt"),
        system_message=generate_prompt("prompts/agents/conversation-delegation.prompt"),
        structured_output=CDMemory,
        llm_config=llm_CDA_config,
        code_execution_config=False,
        max_consecutive_auto_reply=10,
        human_input_mode="NEVER",
        default_auto_reply="Conversation Delegation Agent has finished its conversation. ",
        function_map=None,  # No registered functions, by default it is None.
        is_termination_msg=lambda msg: "-----END OF CONVERSATION-----" in msg["content"].lower()
    )


    KIA = MemoryAgent(
        name = "KnowledgeIntegrationAgent",
        description=generate_prompt("prompts/agents/knowledge-integration.prompt"),
        system_message=generate_prompt("prompts/agents/knowledge-integration.prompt"),
        llm_config=llm_config,
        code_execution_config=False,
        max_consecutive_auto_reply=10,
        human_input_mode="NEVER",
        default_auto_reply="Conversation Delegation Agent has finished its conversation. ",
        function_map=None,  # No registered functions, by default it is None.
        structured_output=ComponentsMemory,
    )

    ERA = MemoryAgent(
        name = "EvaluateRefinementAgent",
        description=generate_prompt("prompts/agents/evaluate-and-refine.prompt"),
        system_message=generate_prompt("prompts/agents/evaluate-and-refine.prompt"),
        llm_config=llm_config,
        code_execution_config=False,
        max_consecutive_auto_reply=10,
        human_input_mode="TERMINATE",
        default_auto_reply="Conversation Delegation Agent has finished its conversation. ",
        function_map=None,  # No registered functions, by default it is None.
        structured_output=ComponentsMemory
    )

    DJE = AssistantAgent(
        name="DocumentationEngineer",
        description=generate_prompt("prompts/agents/documentation.prompt"),
        system_message=generate_prompt("prompts/agents/documentation.prompt"),
        llm_config=llm_config,
        code_execution_config=False,
    )

    # create a UserProxyAgent instance for interacting with the user
    user_proxy = UserProxyAgent(
        name="user_proxy",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=10,
        is_termination_msg=lambda x: x.get("content", "").rstrip().endswith("TERMINATE"),
        code_execution_config=False,
        llm_config=llm_config,
        system_message="""Reply TERMINATE if the task has been solved at full satisfaction.
    Otherwise, reply CONTINUE, and the reason why the task is not solved yet.""",
    )
    
    return CDA, DEA, MLA, IA, BOA, KIA, ERA, DJE, user_proxy