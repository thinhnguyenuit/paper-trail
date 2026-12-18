from http import HTTPStatus

from fastapi import APIRouter

router = APIRouter()


@router.get("")
def health_check():
    return {HTTPStatus.OK: "Healthy"}
