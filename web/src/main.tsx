import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import "./index.css";
import { AppLayout, PublicLayout } from "./components/Layout";
import { AppDql, Keys, Messages, Models, Overview, Projects } from "./pages/AppPages";
import Landing from "./pages/Landing";
import ProjectPage from "./pages/ProjectPage";
import { Contact, DqlDocs, Login, Privacy, Terms } from "./pages/Public";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <BrowserRouter>
      <Routes>
        <Route element={<PublicLayout />}>
          <Route path="/" element={<Landing />} />
          <Route path="/login" element={<Login />} />
          <Route path="/dql" element={<DqlDocs />} />
          <Route path="/terms" element={<Terms />} />
          <Route path="/privacy" element={<Privacy />} />
          <Route path="/contact" element={<Contact />} />
        </Route>
        <Route path="/app" element={<AppLayout />}>
          <Route index element={<Overview />} />
          <Route path="projects" element={<Projects />} />
          <Route path="projects/:id" element={<ProjectPage />} />
          <Route path="models" element={<Models />} />
          <Route path="keys" element={<Keys />} />
          <Route path="messages" element={<Messages />} />
          <Route path="dql" element={<AppDql />} />
        </Route>
        <Route path="*" element={<PublicLayout />}>
          <Route path="*" element={<div className="mx-auto max-w-xl px-6 py-24 text-center"><h1 className="text-2xl font-semibold">Page not found</h1><a href="/" className="mt-4 inline-block text-wheat-400">Back home</a></div>} />
        </Route>
      </Routes>
    </BrowserRouter>
  </React.StrictMode>,
);
