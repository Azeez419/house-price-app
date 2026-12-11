
from pydantic import BaseModel, Field


class HouseFeatures(BaseModel):
    MedInc: float = Field(..., gt=0, description="Median income in the area")
    HouseAge: float = Field(..., gt=0, description="Median house age")
    AveRooms: float = Field(..., gt=0, description="Average rooms per household")
    AveBedrms: float = Field(..., gt=0, description="Average bedrooms per household")
    Population: float = Field(..., gt=0, description="Block population")
    AveOccup: float = Field(..., gt=0, description="Average household occupancy")
    Latitude: float = Field(..., ge=32, le=42, description="Latitude")
    Longitude: float = Field(..., ge=-125, le=-114, description="Longitude")
