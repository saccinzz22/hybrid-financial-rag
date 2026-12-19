import "./style.css";
export const metadata = {
  title: "FiQA | Financial research",
  description: "Compare ranked evidence from historical financial discussions.",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
