import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import App from "./App";

beforeEach(() => localStorage.clear());

describe("App", () => {
  it("starts as one full-screen button in Indonesian", () => {
    render(<App />);
    const start = screen.getByRole("button", { name: /Ketuk di mana saja untuk mulai/ });
    expect(start).toHaveClass("tap-area");
    expect(document.documentElement).toHaveAttribute("lang", "id");
  });

  it("hides the camera picture from screen readers and has a live region", () => {
    const { container } = render(<App />);
    expect(container.querySelector("video")).toHaveAttribute("aria-hidden", "true");
    expect(screen.getByRole("status")).toHaveAttribute("aria-live", "assertive");
  });

  it("switches to English", () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "English" }));
    expect(screen.getByRole("button", { name: /Tap anywhere to start/ })).toBeInTheDocument();
    expect(document.documentElement).toHaveAttribute("lang", "en");
  });

  it("remembers the settings for the next visit", () => {
    const first = render(<App />);
    fireEvent.click(screen.getByRole("checkbox", { name: "Mode pembaca layar" }));
    first.unmount();
    render(<App />);
    expect(screen.getByRole("checkbox", { name: "Mode pembaca layar" })).toBeChecked();
  });

  it("points screen reader users to their mode before the first tap, until it is on", () => {
    render(<App />);
    expect(screen.getByRole("button", { name: /VoiceOver atau TalkBack/ })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("checkbox", { name: "Mode pembaca layar" }));
    expect(screen.queryByRole("button", { name: /VoiceOver/ })).not.toBeInTheDocument();
  });
});
