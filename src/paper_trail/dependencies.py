from typing import Annotated

from fastapi import Depends

from paper_trail.integrations.llm.client import AIClient, get_llm_provider

AIClientDep = Annotated[AIClient, Depends(get_llm_provider, scope="lifespan")]
