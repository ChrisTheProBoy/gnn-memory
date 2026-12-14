from pydantic import BaseModel, Field
from typing import List

class ClassInfo(BaseModel):
    name: str = Field(..., description="Name of the parsed class")
    methods: List[str] = Field(default_factory=list, description="List of method names defined in the class")
    inherits_from: List[str] = Field(default_factory=list, description="Base classes inherited by this class")

class DependencyPayload(BaseModel):
    imports: List[str] = Field(default_factory=list, description="List of imported modules or symbols")
    modules: List[str] = Field(
        default_factory=list,
        description="Full dotted module paths as written in the source, used for import resolution",
    )
    classes: List[ClassInfo] = Field(default_factory=list, description="Metadata about classes defined in the file")
