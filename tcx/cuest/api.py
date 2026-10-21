"""Checked cuEST calls and caller-owned workspace lifetimes."""

from attrs import define
import cupy as cp
import cuest.bindings as ce
import numpy as np

from contextlib import contextmanager, ExitStack
from collections.abc import Callable, Iterable, Iterator
from typing import Any, Self


WORKSPACE_DESCRIPTOR = np.dtype(
    [("host", np.uint64), ("device", np.uint64)], align=True
)


type Attribute = tuple[int, Callable[[Any], Any], Any | None]


@contextmanager
def parameters(
    ptype: ce.CuestParametersType, attrs: Iterable[Attribute] = ()
) -> Iterator[ce.Parameters]:
    """Attributes are (attribute, ce.data_* wrapper, value); None values are skipped."""
    p = ce.Parameters()
    call(ce.cuestParametersCreate, parametersType=ptype, outParameters=p)
    try:
        for attribute, wrap, value in attrs:
            if value is not None:
                call(
                    ce.cuestParametersConfigure,
                    parametersType=ptype,
                    parameters=p,
                    attribute=attribute,
                    attributeValue=wrap(value),
                )
        yield p
    finally:
        call(ce.cuestParametersDestroy, parametersType=ptype, parameters=p)


def create[T](
    stack: ExitStack,
    query: Callable[..., ce.CuestStatus],
    run: Callable[..., ce.CuestStatus],
    destroy: Callable[..., ce.CuestStatus],
    out: T,
    destroy_as: str = "handle",
    **kw: Any,
) -> T:
    persistent = np.zeros(1, dtype=WORKSPACE_DESCRIPTOR)
    temporary = np.zeros(1, dtype=WORKSPACE_DESCRIPTOR)
    call(
        query,
        persistentWorkspaceDescriptor=persistent.ctypes.data,
        temporaryWorkspaceDescriptor=temporary.ctypes.data,
        **kw,
    )
    persistent = Workspace.alloc(persistent)
    temporary = Workspace.alloc(temporary)
    call(
        run,
        persistentWorkspace=persistent.pointer,
        temporaryWorkspace=temporary.pointer,
        **kw,
    )

    def cleanup(workspace: Workspace = persistent) -> None:
        # Retain persistent buffers until after the dependent object is destroyed.
        call(destroy, **{destroy_as: out})

    stack.callback(cleanup)
    cp.cuda.Stream.null.synchronize()
    return out


def compute(
    query: Callable[..., ce.CuestStatus], run: Callable[..., ce.CuestStatus], **kw: Any
) -> None:
    temporary = np.zeros(1, dtype=WORKSPACE_DESCRIPTOR)
    call(query, temporaryWorkspaceDescriptor=temporary.ctypes.data, **kw)
    temporary = Workspace.alloc(temporary)
    call(run, temporaryWorkspace=temporary.pointer, **kw)
    cp.cuda.Stream.null.synchronize()


def call(fn: Callable[..., ce.CuestStatus], **kw: Any) -> None:
    # Pass cupy arrays as device pointers
    kw = {k: _pointer(v) if isinstance(v, cp.ndarray) else v for k, v in kw.items()}
    status = fn(**kw)
    if status != ce.CuestStatus.CUEST_STATUS_SUCCESS:
        raise RuntimeError(f"{fn.__name__}: {status}")


def variable_buffer(device_bytes: int) -> np.ndarray:
    return np.array([(0, device_bytes)], dtype=WORKSPACE_DESCRIPTOR)


@define
class Workspace:
    host: np.ndarray
    device: cp.ndarray
    pointers: np.ndarray

    @classmethod
    def alloc(cls, descriptor: np.ndarray) -> Self:
        host = np.empty(int(descriptor["host"][0]), dtype=np.uint8)
        device = cp.empty(int(descriptor["device"][0]), dtype=cp.uint8)
        pointers = np.array(
            [host.ctypes.data, host.nbytes, device.data.ptr, device.nbytes],
            dtype=np.uint64,
        )
        return cls(host, device, pointers)

    @property
    def pointer(self) -> int:
        return self.pointers.ctypes.data


def _pointer(a: cp.ndarray) -> ce.Pointer:
    assert a.flags.c_contiguous
    return ce.Pointer(a.data.ptr)
